import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    Kết hợp Base Loss (nhánh [CLS] với nhãn thật) và Distillation Loss
    (nhánh [DIST] học theo ResNet Teacher đã đóng băng trọng số).
    """
    def __init__(
        self,
        teacher_model: nn.Module,
        distillation_type: str = "hard",
        alpha: float = 0.5,
        tau: float = 1.0,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        assert distillation_type in ("hard", "soft"), "distillation_type phải là 'hard' hoặc 'soft'"
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        for p in self.teacher_model.parameters():
            p.requires_grad = False

        self.distillation_type = distillation_type
        self.alpha = alpha
        self.tau = tau
        self.label_smoothing = label_smoothing

    def _base_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 2:
            # Nhãn mềm đã trộn từ Mixup/CutMix có shape (B, num_classes)
            return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        return F.cross_entropy(logits, targets, label_smoothing=self.label_smoothing)

    def forward(self, inputs: torch.Tensor, outputs, targets: torch.Tensor) -> torch.Tensor:
        cls_logits, dist_logits = outputs
        base_loss = self._base_loss(cls_logits, targets)

        with torch.no_grad():
            self.teacher_model.eval()
            teacher_logits = self.teacher_model(inputs)

        if self.distillation_type == "hard":
            teacher_preds = teacher_logits.argmax(dim=-1)
            distill_loss = F.cross_entropy(dist_logits, teacher_preds)
        else:
            T = self.tau
            distill_loss = F.kl_div(
                F.log_softmax(dist_logits / T, dim=-1),
                F.softmax(teacher_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)

        return (1.0 - self.alpha) * base_loss + self.alpha * distill_loss


if __name__ == "__main__":
    # Test nhanh với Teacher và Student giả lập trên CIFAR-100
    dummy_teacher = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 100))
    x = torch.randn(4, 3, 32, 32)
    cls_logits = torch.randn(4, 100, requires_grad=True)
    dist_logits = torch.randn(4, 100, requires_grad=True)
    targets = torch.randint(0, 100, (4,))

    hard_criterion = DistillationLoss(dummy_teacher, distillation_type="hard", alpha=0.5)
    soft_criterion = DistillationLoss(dummy_teacher, distillation_type="soft", alpha=0.5, tau=2.0)

    loss_hard = hard_criterion(x, (cls_logits, dist_logits), targets)
    loss_soft = soft_criterion(x, (cls_logits, dist_logits), targets)
    loss_hard.backward()

    print(f"Hard Distillation Loss: {loss_hard.item():.4f}")
    print(f"Soft Distillation Loss: {loss_soft.item():.4f}")
    print(f"Teacher frozen OK     : {all(p.grad is None for p in dummy_teacher.parameters())}")