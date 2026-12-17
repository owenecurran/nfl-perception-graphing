"""Run the project end to end.

  python run_pipeline.py --synthetic --quick     # test everything on FAKE perception data
  python run_pipeline.py                         # real run, after the collectors have run

Stages: nflverse features -> surprise scores -> news flags -> impact score (+ Q6)
        -> prop lines (over/under) -> perception spikes/tone -> labels + evidence
        -> models (Q1-Q2) -> analyses (Q1 lines, Q3-Q5, Q2 by audience, label checks)
"""
import argparse
import warnings

import config
from src import analysis, expected, features, flags, impact, labels, prop_lines, train

warnings.filterwarnings("ignore", category=FutureWarning)
NOTEBOOK_TABLE = config.ROOT / "notebook" / "model_table.parquet"


def export_notebook_table(pg):
    """The columns the class notebook (notebook/nfl_perception.ipynb) reads: ids, every model
    input and the parts of the label."""
    from src.models import FEATURE_GROUPS, PERCEPTION_CONTEXT
    cols = (["player_id", "player_display_name", "position", "team", "season", "week", "game_id"]
            + FEATURE_GROUPS["all"] + PERCEPTION_CONTEXT
            + ["wiki_spike", "reddit_spike", "yt_spike", "spike", "n_tone_items", "n_positive",
               "n_critical", "n_toned", "net_tone", "label"])
    pg[[c for c in dict.fromkeys(cols) if c in pg.columns]].to_parquet(NOTEBOOK_TABLE, index=False)
    print(f"    notebook table written to {NOTEBOOK_TABLE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="use fabricated perception data to test the code (results are meaningless)")
    ap.add_argument("--quick", action="store_true", help="3 tuning trials, 200 bootstrap draws")
    ap.add_argument("--trials", type=int, default=config.N_TUNING_TRIALS)
    args = ap.parse_args()
    if args.quick:
        args.trials = 3
        config.BOOTSTRAP_REPS = 200
    if args.synthetic:
        config.OUTPUT_DIR = config.OUTPUT_DIR / "SYNTHETIC_TEST_ONLY"
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print("!! SYNTHETIC perception data: outputs test the code only, do not report them !!")

    print("1/6 Building player-game table from nflverse ...")
    pg = features.build_player_games(config.SEASONS)
    print(f"    {len(pg)} player-games, seasons {pg['season'].min()}-{pg['season'].max()}")

    print("2/6 Expected points and surprise scores ...")
    pg = expected.add_surprise(pg)
    pg = expected.add_opportunity(pg)       # in-game expected points from his chances (Q3 luck)
    pg = features.add_pay_and_draft(pg)     # contract share of the cap, draft pick (shared model context)

    print("3/6 News flags and snap limits ...")
    pg = flags.add_flags(pg, config.SEASONS)

    print("4/6 Impact model and Q6 ...")
    pg = impact.add_impact_score(pg)
    print(impact.run_q6(pg).to_string(index=False))
    pg = prop_lines.add_prop_summary(pg)      # lines, over/under, spread and total results

    print("5/6 Perception spikes, tone and labels ...")
    pg = labels.add_labels(labels.add_perception(pg, synthetic=args.synthetic))
    pg.to_parquet(config.PROCESSED_DIR / ("labeled_SYNTHETIC.parquet" if args.synthetic
                                          else "labeled.parquet"), index=False)
    print("    label counts:", pg["label"].value_counts(dropna=False).sort_index().to_dict())
    if not args.synthetic and config.OUTPUT_DIR == config.ROOT / "outputs":
        export_notebook_table(pg)           # real runs only; scratch trials change OUTPUT_DIR
    ev = labels.build_evidence(pg, synthetic=args.synthetic)
    print(f"    {len(ev)} posts/videos saved as evidence for the labels")

    print("6/6 Models (Q1-Q2) and analyses (Q3-Q5) ...")
    train.run(pg, n_trials=args.trials)
    print(analysis.q1_lines_vs_reaction(pg)[0].round(3).to_string(index=False))
    print(analysis.q3_disagreement(pg).to_string(index=False))
    luck = analysis.q3_luck(pg)
    if luck is not None:
        print(luck[luck["positions"] == "all positions"].round(4).to_string(index=False))
    q4, _ = analysis.q4_asymmetry(pg)
    print(q4.to_string(index=False))
    within, _ = analysis.q5_snap_limits(pg)
    print(within.round(3).to_string())
    split = analysis.audience_split(pg)
    if split is not None:
        eff = split[2]
        print(eff[eff["driver"] != "fantasy minus efficiency"].round(3).to_string(index=False))
    pay = analysis.pay_and_pedigree(pg)
    if pay is not None:
        print(pay.round(3).to_string(index=False))
    harsh = None if args.synthetic else analysis.judged_harsher(pg)   # reads the real comment file
    if harsh is not None:
        print(harsh[2].round(3).to_string(index=False))
    bets = analysis.betting_talk(pg)
    if bets is not None:
        print(bets[0][bets[0]["group"].isin(["all games", "his lines", "label"])]
              .round(3).to_string(index=False))
        print(bets[1].round(3).to_string(index=False))
    print(analysis.source_agreement(pg).round(3).to_string(index=False))
    wiki = None if args.synthetic else labels.wiki_views()
    if wiki is not None:
        print(analysis.reaction_duration(pg, wiki)[1].round(3).to_string(index=False))
    print(f"Done. Tables are in {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
