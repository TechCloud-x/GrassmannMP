import matplotlib
matplotlib.use('Agg')

import torch

from common.variables import SEED, BANDIT_T, BURN_IN_T
from common.variables_multi import MC_MULTI
from common.randomization_tools import set_seed
from common.config_print import print_config
from common.experiment_io import (
    experiment_output_dir, save_config_snapshot,
    save_results_txt,
)
from common.plotting import plot_experiment
from common.metrics import format_metric_table, METRICS_MULTI
from common.experiment_runner import run_all_baselines

from games.multi.npg_multi import MultiFollowerNPG
from MultiBaselines.registry_multi_npg import ALL_BASELINES_MULTI_NPG


EXPERIMENT = "multi_npg"


def build_burned_in_game() -> MultiFollowerNPG:
    game = MultiFollowerNPG(T=BURN_IN_T)
    game.simulate()
    return game


def main() -> None:
    print_config(EXPERIMENT.upper())
    set_seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    data_dir, model_dir = experiment_output_dir(EXPERIMENT)
    save_config_snapshot(model_dir)
    print(f"Output dirs: data={data_dir}  models={model_dir}")

    ref_game = build_burned_in_game()
    _, r_opt = ref_game.optimize_leader()
    print(f"Oracle r_opt (sum across K={ref_game.K} followers) = {r_opt:.6f}   "
          f"(T·r_opt = {BANDIT_T * r_opt:.4f})")

    results = run_all_baselines(
        baseline_classes=ALL_BASELINES_MULTI_NPG,
        make_burned_in_game=build_burned_in_game,
        horizon=BANDIT_T,
        n_trials=MC_MULTI,
        r_opt=r_opt,
        seed_base=SEED,
        device=device,
    )

    save_results_txt(
        results, data_dir / "results.txt",
        experiment_name=EXPERIMENT.upper(),
        horizon=BANDIT_T, n_trials=MC_MULTI, seed=SEED,
    )
    print(f"Per-trial results saved -> {data_dir / 'results.txt'}")

    regret_trials = {name: d["regret"] for name, d in results.items()}
    reward_trials = {name: d["reward"] for name, d in results.items()}

    plot_experiment(
        regret_trials,
        ylabel="Cumulative Regret",
        title=f"Multi-NPG (K={ref_game.K}): Average Cumulative Regret",
        save_path=data_dir / "average_regret",
        display_ci=False,
    )
    plot_experiment(
        reward_trials,
        ylabel="Cumulative Leader Reward",
        title=f"Multi-NPG (K={ref_game.K}): Average Cumulative Reward",
        save_path=data_dir / "average_reward",
        display_ci=False,
    )
    print(f"Plots saved -> {data_dir}")

    format_metric_table(
        results, data_dir / "metric_result.txt",
        experiment_name=EXPERIMENT.upper(),
        horizon=BANDIT_T, r_opt=r_opt,
        metrics_list=METRICS_MULTI,
    )
    print(f"Metric table saved -> {data_dir / 'metric_result.txt'}")


if __name__ == "__main__":
    main()
