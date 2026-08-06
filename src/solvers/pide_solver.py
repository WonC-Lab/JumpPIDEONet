import torch
import torch.nn as nn
import torch.optim as optim
import time
from ..operators.pide_generator import PIDEInfinitesimalGenerator
from ..operators.obstacle_proj import compute_kkt_complementarity_loss


class PIDESolverTrainer:
    """
    Physics-Constrained Jump-Diffusion PIDE Operator Training Engine.
    Enforces PIDE PDE residuals, terminal payoff conditions, and free boundary
    KKT obstacle complementarity constraints.
    """
    def __init__(self, model: nn.Module, generator: PIDEInfinitesimalGenerator,
                 lr: float = 1e-3, w_terminal: float = 100.0, w_kkt: float = 10.0,
                 kkt_warmup_epochs: int = 200):
        self.model = model
        self.generator = generator
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=2000, eta_min=1e-5)
        
        self.w_terminal = w_terminal
        self.w_kkt_target = w_kkt
        self.kkt_warmup_epochs = kkt_warmup_epochs
        self._current_epoch = 0

    @property
    def w_kkt(self):
        """Linear warm-up of KKT weight to prevent gradient explosion."""
        if self.kkt_warmup_epochs <= 0:
            return self.w_kkt_target
        frac = min(1.0, self._current_epoch / self.kkt_warmup_epochs)
        return self.w_kkt_target * frac

    def generate_collocation_points(self, batch_size: int, S_min: float = 50.0,
                                     S_max: float = 150.0, T_max: float = 1.0,
                                     device: torch.device = torch.device("cpu")):
        """
        Generates interior & boundary collocation points.
        """
        # Interior spacetime points (t in [0, T], S in [S_min, S_max])
        t_interior = torch.rand(batch_size, 1, device=device) * T_max
        S_interior = S_min + torch.rand(batch_size, self.generator.num_assets, device=device) * (S_max - S_min)
        
        # Terminal points (t = T)
        t_terminal = torch.full((batch_size, 1), T_max, device=device)
        S_terminal = S_min + torch.rand(batch_size, self.generator.num_assets, device=device) * (S_max - S_min)
        
        return (t_interior, S_interior), (t_terminal, S_terminal)

    def train_step(self, batch_size: int = 128, device: torch.device = torch.device("cpu")):
        """
        Executes a single physics-constrained optimization step.
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        (t_int, S_int), (t_term, S_term) = self.generate_collocation_points(batch_size, device=device)
        
        # 1. Terminal Payoff Loss: V(T, S) == h(S)
        V_term = self.model(t_term, S_term)
        payoff_term = self.model.obstacle_layer.payoff(S_term)
        loss_terminal = torch.mean((V_term - payoff_term) ** 2)
        
        # 2. PIDE Residual & KKT Complementarity Loss
        pide_residual = self.generator(self.model, t_int, S_int)
        loss_pide = torch.mean(pide_residual ** 2)
        
        V_int = self.model(t_int, S_int)
        payoff_int = self.model.obstacle_layer.payoff(S_int)
        loss_kkt = compute_kkt_complementarity_loss(pide_residual, V_int, payoff_int)
        
        # Total Physics-Informed Loss (w_kkt warmed up gradually)
        total_loss = loss_pide + self.w_terminal * loss_terminal + self.w_kkt * loss_kkt
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.scheduler.step()
        
        return {
            "total_loss": total_loss.item(),
            "loss_pide": loss_pide.item(),
            "loss_terminal": loss_terminal.item(),
            "loss_kkt": loss_kkt.item(),
        }

    def train(self, num_epochs: int = 1000, batch_size: int = 128, log_interval: int = 200,
              device: torch.device = torch.device("cpu")):
        """
        Main training loop.
        """
        self.model.to(device)
        start_time = time.time()
        history = []
        
        for epoch in range(1, num_epochs + 1):
            self._current_epoch = epoch
            metrics = self.train_step(batch_size=batch_size, device=device)
            history.append(metrics)
            
            if epoch % log_interval == 0 or epoch == 1:
                elapsed = time.time() - start_time
                print(f"[Epoch {epoch:4d}/{num_epochs}] Total Loss: {metrics['total_loss']:.6f} | "
                      f"PIDE Residual: {metrics['loss_pide']:.6f} | "
                      f"Terminal Loss: {metrics['loss_terminal']:.6f} | "
                      f"KKT Loss: {metrics['loss_kkt']:.6f} | w_kkt={self.w_kkt:.2f} | ({elapsed:.2f}s)", flush=True)
                
        return history
