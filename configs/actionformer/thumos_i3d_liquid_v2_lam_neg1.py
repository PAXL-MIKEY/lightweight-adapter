_base_ = [
    "../_base_/datasets/thumos-14/features_i3d_pad.py",
    "../_base_/models/actionformer.py",
]

model = dict(
    projection=dict(in_channels=2048, input_pdrop=0.2),
    neck=dict(
        type="LiquidFPNIdentityV2",
        in_channels=512,
        out_channels=512,
        num_levels=6,
        kernel_size=3,
        dt=1.0,
        lam_init=-1.0,
        adapter_levels=6,
        share_adapter=True,
    ),
)

solver = dict(
    train=dict(batch_size=1, num_workers=2),
    val=dict(batch_size=1, num_workers=1),
    test=dict(batch_size=1, num_workers=1),
    clip_grad_norm=1,
    ema=True,
)

optimizer = dict(type="AdamW", lr=5e-5, weight_decay=0.05, paramwise=True)
scheduler = dict(type="LinearWarmupCosineAnnealingLR", warmup_epoch=3, max_epoch=20)

inference = dict(load_from_raw_predictions=False, save_raw_prediction=False)
post_processing = dict(
    nms=dict(
        use_soft_nms=True,
        sigma=0.5,
        max_seg_num=2000,
        iou_threshold=0.1,
        min_score=0.001,
        multiclass=True,
        voting_thresh=0.7,
    ),
    save_dict=False,
)

workflow = dict(
    logging_interval=20,
    checkpoint_interval=1,
    val_loss_interval=1,
    val_eval_interval=5,
    val_start_epoch=10,
)

work_dir = "exps/thumos/actionformer_i3d_liquid_v2_lam_neg1"
