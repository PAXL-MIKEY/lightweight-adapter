# Functions for 1D NMS, modified from:
# https://github.com/open-mmlab/mmcv/blob/master/mmcv/ops/nms.py
import numpy as np
import torch

try:
    import nms_1d_cpu
except ImportError:
    class _NMS1DCPUFallback:
        @staticmethod
        def nms(segs, scores, iou_threshold):
            if segs.numel() == 0:
                return torch.empty((0,), dtype=torch.long, device=segs.device)

            segs_np = segs.detach().cpu().numpy().astype(np.float32, copy=False)
            scores_np = scores.detach().cpu().numpy().astype(np.float32, copy=False)
            x1 = segs_np[:, 0]
            x2 = segs_np[:, 1]
            areas = x2 - x1 + 1e-6
            order = scores_np.argsort()[::-1]
            keep = []

            while order.size > 0:
                idx = order[0]
                keep.append(idx)

                rest = order[1:]
                if rest.size == 0:
                    break
                left = np.maximum(x1[idx], x1[rest])
                right = np.minimum(x2[idx], x2[rest])
                inter = np.maximum(0.0, right - left)
                overlap = inter / (areas[idx] + areas[rest] - inter)
                order = rest[overlap < iou_threshold]

            return torch.as_tensor(keep, dtype=torch.long, device=segs.device)

        @staticmethod
        def softnms(segs, scores, dets, iou_threshold, sigma, min_score, method, t1, t2):
            if segs.numel() == 0:
                return torch.empty((0,), dtype=torch.long, device=segs.device)

            segs_np = segs.detach().cpu().numpy().astype(np.float32, copy=False)
            x1 = segs_np[:, 0].copy()
            x2 = segs_np[:, 1].copy()
            scores_np = scores.detach().cpu().numpy().astype(np.float32, copy=True)
            areas = x2 - x1 + 1e-6
            inds = np.arange(segs.size(0), dtype=np.int64)
            dets_np = np.zeros((segs.size(0), 3), dtype=np.float32)
            num_segs = int(segs.size(0))

            for i in range(segs.size(0)):
                if i >= num_segs:
                    break

                max_pos = i + int(np.argmax(scores_np[i:num_segs]))
                ix1 = float(x1[max_pos])
                ix2 = float(x2[max_pos])
                iscore = float(scores_np[max_pos])
                iarea = float(areas[max_pos])
                iind = int(inds[max_pos])

                dets_np[i] = (ix1, ix2, iscore)

                x1[max_pos], x1[i] = x1[i], ix1
                x2[max_pos], x2[i] = x2[i], ix2
                scores_np[max_pos], scores_np[i] = scores_np[i], iscore
                areas[max_pos], areas[i] = areas[i], iarea
                inds[max_pos], inds[i] = inds[i], iind

                start = i + 1
                if start >= num_segs:
                    continue

                rest = slice(start, num_segs)
                left = np.maximum(ix1, x1[rest])
                right = np.minimum(ix2, x2[rest])
                inter = np.maximum(0.0, right - left)
                overlap = inter / (iarea + areas[rest] - inter)

                if method == 0:
                    weights = np.ones_like(overlap, dtype=np.float32)
                    weights[overlap >= iou_threshold] = 0.0
                elif method == 1:
                    weights = np.ones_like(overlap, dtype=np.float32)
                    keep = overlap >= iou_threshold
                    weights[keep] = 1.0 - overlap[keep]
                elif method == 2:
                    weights = np.exp(-(overlap * overlap) / sigma).astype(np.float32)
                elif method == 3:
                    weights = np.ones_like(overlap, dtype=np.float32)
                    keep = overlap >= (t1 + t2 * iarea)
                    weights[keep] = np.exp(-(overlap[keep] * overlap[keep]) / sigma)
                else:
                    weights = np.ones_like(overlap, dtype=np.float32)

                scores_np[rest] *= weights
                keep = scores_np[rest] >= min_score
                keep_count = int(np.count_nonzero(keep))
                if keep_count != keep.size:
                    end = start + keep_count
                    x1[start:end] = x1[rest][keep]
                    x2[start:end] = x2[rest][keep]
                    scores_np[start:end] = scores_np[rest][keep]
                    areas[start:end] = areas[rest][keep]
                    inds[start:end] = inds[rest][keep]
                    num_segs = end

            dets[:num_segs].copy_(torch.from_numpy(dets_np[:num_segs]).to(dets.device))
            return torch.from_numpy(inds[:num_segs].copy()).to(device=segs.device)

    nms_1d_cpu = _NMS1DCPUFallback()


class NMSop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, segs, scores, cls_idxs, iou_threshold, min_score, max_num):
        # vanilla nms will not change the score, so we can filter segs first
        is_filtering_by_score = min_score > 0
        if is_filtering_by_score:
            valid_mask = scores > min_score
            segs, scores = segs[valid_mask], scores[valid_mask]
            cls_idxs = cls_idxs[valid_mask]
            valid_inds = torch.nonzero(valid_mask, as_tuple=False).squeeze(dim=1)

        # nms op; return inds that is sorted by descending order
        inds = nms_1d_cpu.nms(
            segs.contiguous().cpu(),
            scores.contiguous().cpu(),
            iou_threshold=float(iou_threshold),
        )
        # cap by max number
        if max_num > 0:
            inds = inds[: min(max_num, len(inds))]
        # return the sorted segs / scores
        sorted_segs = segs[inds]
        sorted_scores = scores[inds]
        sorted_cls_idxs = cls_idxs[inds]
        return sorted_segs.clone(), sorted_scores.clone(), sorted_cls_idxs.clone()


class SoftNMSop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, segs, scores, cls_idxs, iou_threshold, sigma, min_score, method, max_num, t1, t2):
        # pre allocate memory for sorted results
        dets = segs.new_empty((segs.size(0), 3), device="cpu")
        # softnms op, return dets that stores the sorted segs / scores
        inds = nms_1d_cpu.softnms(
            segs.cpu(),
            scores.cpu(),
            dets.cpu(),
            iou_threshold=float(iou_threshold),
            sigma=float(sigma),
            min_score=float(min_score),
            method=int(method),
            t1=float(t1),
            t2=float(t2),
        )
        # cap by max number
        if max_num > 0:
            n_segs = min(len(inds), max_num)
        else:
            n_segs = len(inds)
        sorted_segs = dets[:n_segs, :2]
        sorted_scores = dets[:n_segs, 2]
        sorted_cls_idxs = cls_idxs[inds]
        sorted_cls_idxs = sorted_cls_idxs[:n_segs]
        return sorted_segs.clone(), sorted_scores.clone(), sorted_cls_idxs.clone()


def seg_voting(nms_segs, all_segs, all_scores, iou_threshold, score_offset=1.5):
    """
    blur localization results by incorporating side segs.
    this is known as bounding box voting in object detection literature.
    slightly boost the performance around iou_threshold
    """

    # *_segs : N_i x 2, all_scores: N,
    # apply offset
    offset_scores = all_scores + score_offset

    # computer overlap between nms and all segs
    # construct the distance matrix of # N_nms x # N_all
    num_nms_segs, num_all_segs = nms_segs.shape[0], all_segs.shape[0]
    ex_nms_segs = nms_segs[:, None].expand(num_nms_segs, num_all_segs, 2)
    ex_all_segs = all_segs[None, :].expand(num_nms_segs, num_all_segs, 2)

    # compute intersection
    left = torch.maximum(ex_nms_segs[:, :, 0], ex_all_segs[:, :, 0])
    right = torch.minimum(ex_nms_segs[:, :, 1], ex_all_segs[:, :, 1])
    inter = (right - left).clamp(min=0)

    # lens of all segments
    nms_seg_lens = ex_nms_segs[:, :, 1] - ex_nms_segs[:, :, 0]
    all_seg_lens = ex_all_segs[:, :, 1] - ex_all_segs[:, :, 0]

    # iou
    iou = inter / (nms_seg_lens + all_seg_lens - inter)

    # get neighbors (# N_nms x # N_all) / weights
    seg_weights = (iou >= iou_threshold).to(all_scores.dtype) * all_scores[None, :]
    seg_weights /= torch.sum(seg_weights, dim=1, keepdim=True)
    refined_segs = seg_weights @ all_segs

    return refined_segs


def batched_nms(
    segs,
    scores,
    cls_idxs,
    iou_threshold=0.0,  # does not matter when use soft nms
    min_score=0.0,
    max_seg_num=100,
    use_soft_nms=True,
    multiclass=True,
    sigma=0.5,
    voting_thresh=0.0,  # set 0 to disable
    method=2,  # 0: vanilla nms, 1: linear, 2: gaussian, 3: improved gaussian
    t1=0,  # only used in improved gaussian for better recall
    t2=0,  # only used in improved gaussian for better recall
):
    # method 2 means we use gaussian soft-nms, so iou_threshold does not matter

    # make sure the inputs are float
    segs = segs.float()
    scores = scores.float()

    # Based on Detectron2 implementation,
    num_segs = segs.shape[0]
    # corner case, no prediction outputs
    if num_segs == 0:
        return (
            torch.zeros([0, 2]),
            torch.zeros([0]),
            torch.zeros([0], dtype=cls_idxs.dtype),
        )

    if multiclass:
        # multiclass nms: apply nms on each class independently
        new_segs, new_scores, new_cls_idxs = [], [], []
        for class_id in torch.unique(cls_idxs):
            curr_indices = torch.where(cls_idxs == class_id)[0]
            # soft_nms vs nms
            if use_soft_nms:
                sorted_segs, sorted_scores, sorted_cls_idxs = SoftNMSop.apply(
                    segs[curr_indices],
                    scores[curr_indices],
                    cls_idxs[curr_indices],
                    iou_threshold,
                    sigma,
                    min_score,
                    method,
                    max_seg_num,
                    t1,
                    t2,
                )
            else:
                sorted_segs, sorted_scores, sorted_cls_idxs = NMSop.apply(
                    segs[curr_indices],
                    scores[curr_indices],
                    cls_idxs[curr_indices],
                    iou_threshold,
                    min_score,
                    max_seg_num,
                )
            # disable seg voting for multiclass nms, no sufficient segs

            # fill in the class index
            new_segs.append(sorted_segs)
            new_scores.append(sorted_scores)
            new_cls_idxs.append(sorted_cls_idxs)

        # cat the results
        new_segs = torch.cat(new_segs)
        new_scores = torch.cat(new_scores)
        new_cls_idxs = torch.cat(new_cls_idxs)

    else:
        # class agnostic
        if use_soft_nms:
            new_segs, new_scores, new_cls_idxs = SoftNMSop.apply(
                segs,
                scores,
                cls_idxs,
                iou_threshold,
                sigma,
                min_score,
                method,
                max_seg_num,
                t1,
                t2,
            )
        else:
            new_segs, new_scores, new_cls_idxs = NMSop.apply(
                segs,
                scores,
                cls_idxs,
                iou_threshold,
                min_score,
                max_seg_num,
            )
        # seg voting
        if voting_thresh > 0:
            new_segs = seg_voting(new_segs, segs, scores, voting_thresh)

    # sort based on scores and return
    # truncate the results based on max_seg_num
    _, idxs = new_scores.sort(descending=True)
    max_seg_num = min(max_seg_num, new_segs.shape[0])
    # needed for multiclass NMS
    new_segs = new_segs[idxs[:max_seg_num]]
    new_scores = new_scores[idxs[:max_seg_num]]
    new_cls_idxs = new_cls_idxs[idxs[:max_seg_num]]
    return new_segs, new_scores, new_cls_idxs
