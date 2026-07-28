import torch

from trainers.base import BaseTrainer


def test_load_ckpt_before_ddp_wrapping(tmp_path):
    source_model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        source_model.weight.fill_(2.5)
        source_model.bias.fill_(-0.75)

    source_optimizer = torch.optim.AdamW(source_model.parameters(), lr=5e-4)
    source_scheduler = torch.optim.lr_scheduler.StepLR(
        source_optimizer, step_size=150, gamma=0.5
    )
    checkpoint_path = tmp_path / "model_epoch_149.pth"
    torch.save(
        {
            "epoch": 149,
            "model_state_dict": source_model.state_dict(),
            "optimizer_state_dict": source_optimizer.state_dict(),
            "scheduler_state_dict": source_scheduler.state_dict(),
            "scaler_state_dict": None,
        },
        checkpoint_path,
    )

    trainer = BaseTrainer.__new__(BaseTrainer)
    trainer.model = torch.nn.Linear(2, 1)
    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=1e-3)
    trainer.scheduler = torch.optim.lr_scheduler.StepLR(
        trainer.optimizer, step_size=150, gamma=0.5
    )
    trainer.scaler = torch.amp.GradScaler(enabled=False)
    trainer.use_amp = False
    trainer.dist = True
    trainer.dist_mode = "DDP"
    trainer.device = torch.device("cpu")
    trainer.data_args = {}
    trainer.start_epoch = 0
    trainer.main_log = lambda _message: None

    trainer.load_ckpt(checkpoint_path)

    assert trainer.start_epoch == 150
    torch.testing.assert_close(trainer.model.weight, source_model.weight)
    torch.testing.assert_close(trainer.model.bias, source_model.bias)
    assert trainer.optimizer.param_groups[0]["lr"] == 5e-4

