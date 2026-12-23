"""Shift EmpiricalNormalization mean for 45-dim height scan when re-centering at BUMI_STAND_BASE_Z."""
import sys
import torch


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    shift = 4.0 * 0.473
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    for k, v in sd.items():
        if "normalizer" in k and "mean" in k:
            if v.shape[-1] == 400:
                b = float(v[..., -45:].mean())
                v[..., -45:] -= shift
                print("ACTOR_NORM:", k, round(b, 4), "->", round(float(v[..., -45:].mean()), 4))
            elif v.shape[-1] == 135:
                b = float(v[..., 80:125].mean())
                v[..., 80:125] -= shift
                print("CRITIC_NORM:", k, round(b, 4), "->", round(float(v[..., 80:125].mean()), 4))
    torch.save(ckpt, dst)
    print("SAVED_OK:", dst)


if __name__ == "__main__":
    main()
