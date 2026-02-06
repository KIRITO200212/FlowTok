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

    # ⚠️ 这里给“可跑默认值”，你后面会根据算力改
    config.train = d(
        n_steps=100000,       # 真实训练步数（示例）
        batch_size=64,        # 真实训练 batch（示例）
        mode="cond",
        log_interval=50,
        eval_interval=2000,
        save_interval=5000,
        n_samples_eval=8,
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

    # ✅ COCO shards（你替换成自己的 wds 路径）
    config.dataset = d(
        train_shards_path_or_url="/path/to/coco_train/shard-{000000..000999}.tar",
        eval_shards_path_or_url="/path/to/coco_val/shard-{000000..0000xx}.tar",
        max_train_examples=1_000_000_000,
        num_workers_per_gpu=8,
        resize_shorter_edge=512,
        crop_size=512,
        random_crop=True,
        random_flip=True,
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

    # ✅ 真实评估：必须关 dummy，必须指向真实 stat
    config.eval = d(
        enable_fid=True,
        use_dummy_fid_stat=False,
        fid_stat_path="/opt/tiger/ju/data/coco30k_fid_stat.pth",  # 你实际用的 stat
        inception_weights_path="",  # 可填本地权重路径；留空则走 cache/下载
        max_eval_batches=-1,        # -1 表示跑完整个 eval_dataloader（推荐用于最终对比）
        sample_steps=50,
    )

    return config
