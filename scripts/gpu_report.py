from pathlib import Path
import re
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path("results/gpu")
rows = ["# Практика 2. RTX 2080 Super", "", (root / "hypothesis.md").read_text(), "",
        "| Запуск | Mean reward | Время, с | Захваты | SR | График |",
        "|---|---:|---:|---:|---:|---|"]
for name in ["baseline", "reduced_envs", "box_target_strong", "qpos_strong", "gripper_strong"]:
    folder = root / name
    events = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    tag = next(t for t in events.Tags()["scalars"] if t.lower() in {"training/mean_reward", "train/mean_reward"})
    points = events.Scalars(tag)
    plt.plot([p.step for p in points], [p.value for p in points])
    plt.xlabel("PPO iteration")
    plt.ylabel("Mean reward")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(folder / "reward.png")
    plt.close()
    time = re.search(r"Обучение завершено за (\d+) с", (folder / "train.log").read_text())[1]
    grasp, sr = re.search(r"grasps=(\d+/10) SR=(\d+/10)", (folder / "eval.log").read_text()).groups()
    rows.append(f"| {name} | {points[-1].value:.2f} | {time} | {grasp} | {sr} | [PNG]({name}/reward.png) |")
rows.extend(["", "Во всех пяти запусках модель не захватила куб ни в одном из десяти проверочных эпизодов. Гипотеза о росте частоты захвата при увеличении gripper_box не подтвердилась. Изменение весов меняет шкалу награды, поэтому для сравнения поведения используем SR и захваты при одинаковых начальных условиях.", ""])
(root / "README.md").write_text("\n".join(rows) + "\n")
