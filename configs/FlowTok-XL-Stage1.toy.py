import ml_collections
from dataclasses import dataclass

@dataclass
class Args:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

model = Args(
    learn_sigma=False,
    channels=16,
    use_t2i=True,
    clip_dim=768,
    num_clip_token=77,
    gradient_checking=False,
    cfg_indicator=0.10,
    noising_type="none",
    noising_scale=0.1,
    textVAE=Args(
        num_blocks=6,
        hidden_dim=1024,
        num_attention_heads=8,
        dropout_prob=0.1,
        clip_loss_weight=0.0,
        align_quantized=False,
        use_pretrained=False,
        tokenizer_checkpoint="checkpoints/FlowTiTok_512.bin",
        freeze_encoder=False,
    ),
)

def d(**kwargs):
    return ml_collections.ConfigDict(initial_dictionary=kwargs)

def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 1234
    config.tokenizer_checkpoint = "checkpoints/FlowTiTok_512.bin"

    config.autoencoder = d(
        pretrained_path="assets/stable-diffusion/autoencoder_kl.pth",
        scale_factor=0.23010,
    )

    # 训练：toy 快速闭环
    config.train = d(
        n_steps=200,
        batch_size=2,
        mode="cond",
        log_interval=10,
        eval_interval=50,
        save_interval=100,
        n_samples_eval=1,
    )

    config.optimizer = d(
        name="adamw",
        lr=4e-4,
        weight_decay=0.03,
        betas=(0.9, 0.95),
    )

    config.lr_scheduler = d(
        name="customized",
        warmup_steps=5000,
    )

    config.vq_model = d(
        deterministic=False,
        token_size=16,
        vit_enc_model_size="base",
        vit_dec_model_size="large",
        vit_enc_patch_size=16,
        vit_dec_patch_size=16,
        num_latent_tokens=77,
        is_legacy=False,
        use_rmsnorm=False,
        use_swiglu=True,
        scale_factor=1.0143,
    )

    config.nnet = d(
        name="flowtok-xl",
        model_args=model,
    )

    config.losses = d(
        contrastive_loss_weight=1.0,
        kld_loss_weight=0.01,
    )
    config.loss_coeffs = []

    # toy wds
    config.dataset = d(
        train_shards_path_or_url="/root/autodl-tmp/projects/flowtok_carflow/datasets/toy_wds/shard-{000000..000000}.tar",
        eval_shards_path_or_url="/root/autodl-tmp/projects/flowtok_carflow/datasets/toy_wds/shard-{000000..000000}.tar",
        max_train_examples=1_000_000_000,
        num_workers_per_gpu=1,
        resize_shorter_edge=512,
        crop_size=512,
        random_crop=False,
        random_flip=False,
        dataset_with_class_label=False,
        dataset_with_text_label=True,
        res_ratio_filtering=True,
        pretokenized=False,
    )

    config.sample = d(
        sample_steps=20,
        n_samples=32,
        mini_batch_size=1,
        cfg=False,
        scale=2,
        noise_scale=0.1,
        path="",
    )

    # ✅ 评估：toy 默认 dummy（保证链路通 + 可复现）
    config.eval = d(
        enable_fid=True,
        use_dummy_fid_stat=True,   # toy: 只验证流程，不追求真实 fid 数值
        fid_stat_path="",          # dummy 模式可留空（由代码内部处理）
        inception_weights_path="", # 留空：用本地 cache / 自动下载（如果你实现了路径优先更好）
        max_eval_batches=1,        # toy：固定只跑 1 个 batch，快且稳定
        sample_steps=50,
    )

    return config
