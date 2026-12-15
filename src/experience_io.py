import os
import json
import time
from typing import Any, Dict, Optional


class ExperienceIO:
    @staticmethod
    def build_env_key(args) -> str:
        # Compose environment key using non-iid and noise parameters
        # e.g., nonIID_p_0.7_alpha_10.0_noise_0.0_lowerb_0.0
        p = getattr(args, 'non_iid_prob_class', None)
        alpha = getattr(args, 'alpha_dirichlet', None)
        nsys = getattr(args, 'level_n_system', None)
        nlow = getattr(args, 'level_n_lowerb', None)
        parts = [
            f"p_{p}" if p is not None else "p_?",
            f"alpha_{alpha}" if alpha is not None else "alpha_?",
            f"noise_{nsys}" if nsys is not None else "noise_?",
            f"lowerb_{nlow}" if nlow is not None else "lowerb_?",
        ]
        return "_".join(parts)

    @staticmethod
    def _base_dir(agent_name: str, env_key: str) -> str:
        base = os.path.join("experience", agent_name, env_key)
        os.makedirs(base, exist_ok=True)
        return base

    @staticmethod
    def log_transition(agent_name: str, env_key: str, payload: Dict[str, Any], file_name: str = "transitions.jsonl") -> None:
        base = ExperienceIO._base_dir(agent_name, env_key)
        path = os.path.join(base, file_name)
        # add a timestamp if not present
        if 'ts' not in payload:
            payload['ts'] = time.time()
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    @staticmethod
    def save_model(agent_obj: Any, agent_name: str, env_key: str, tag: Optional[str] = None) -> Optional[str]:
        base = ExperienceIO._base_dir(agent_name, env_key)
        models_dir = os.path.join(base, "models")
        os.makedirs(models_dir, exist_ok=True)
        tag_safe = tag if tag else time.strftime("%Y%m%d_%H%M%S")
        ckpt_path = os.path.join(models_dir, f"{tag_safe}.pth")
        # prefer class-provided save() method
        try:
            if hasattr(agent_obj, 'save') and callable(agent_obj.save):
                agent_obj.save(ckpt_path)
                return ckpt_path
        except Exception:
            pass
        # fallback: try to locate policy_old state_dict
        try:
            import torch  # local import to avoid hard dependency at module import time
            if hasattr(agent_obj, 'policy_old') and hasattr(agent_obj.policy_old, 'state_dict'):
                torch.save(agent_obj.policy_old.state_dict(), ckpt_path)
                return ckpt_path
        except Exception:
            pass
        return None

    @staticmethod
    def save_text(agent_name: str, env_key: str, file_name: str, content: str) -> str:
        base = ExperienceIO._base_dir(agent_name, env_key)
        path = os.path.join(base, file_name)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(content)
        return path 