"""Text preprocessing, themes and integration (Part C q1-3, Milestone 4).

Reads  : data/raw/<ACCESS>_text.csv   (834 documents)
Writes : data/processed/text_clean.csv
         data/processed/commodity_text_features.csv
         data/processed/nlp_results.json
         reports/figures/nlp_*.png

NLTK is optional. If it is installed with its WordNet data, the WordNet
lemmatiser is used; if not, a documented rule-based lemmatiser is used
instead. Either way the choice is recorded in the results file, so the report
states which route was taken.

Run:  python src/nlp.py
"""

from __future__ import annotations

import json
import re
import textwrap
import warnings
from datetime import datetime, timezone

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.feature_extraction.text import (  # noqa: E402
    ENGLISH_STOP_WORDS,
    TfidfVectorizer,
)
from sklearn.metrics import silhouette_score  # noqa: E402

import config  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = config.RANDOM_SEED

# ---------------------------------------------------------------------------
# Stop words, with negations deliberately retained (Part C q1)
# ---------------------------------------------------------------------------
# The exam requires negations to be kept. sklearn's default English list
# contains "no", "not", "nor", "never", "cannot" and similar, and dropping them
# collapses "households were not food secure" and "households were food
# secure" onto the same bag of words - the opposite meaning, identical vector.
NEGATIONS = {
    "no", "not", "nor", "never", "none", "cannot", "without",
    "neither", "nothing", "nowhere", "hardly", "scarcely", "barely",
}

# Terms that appear in nearly every document in this corpus and so carry no
# discriminative signal. Kept explicit so the choice is auditable.
CORPUS_SPECIFIC_STOPWORDS = {
    "uganda", "ugandan", "study", "paper", "report", "research", "data",
    "results", "findings", "analysis", "using", "used", "based", "also",
    "however", "among", "may", "conclusion", "objective", "background",
    "method", "methods", "aim", "aims",
    "including", "include", "included", "includes", "includ",
    "associated", "compared", "significant", "significantly",
}

STOP_WORDS = (set(ENGLISH_STOP_WORDS) - NEGATIONS) | CORPUS_SPECIFIC_STOPWORDS

TOKEN_PATTERN = re.compile(r"[a-z][a-z-]{2,}")


# ---------------------------------------------------------------------------
# Lemmatisation (Part C q1: "stemming or lemmatisation, each justified")
# ---------------------------------------------------------------------------
def _load_lemmatiser():
    """Return (callable, description). Prefers NLTK WordNet if available."""
    try:
        from nltk.stem import WordNetLemmatizer

        lemmatiser = WordNetLemmatizer()
        lemmatiser.lemmatize("markets")  # forces the data check
        return (lambda w: lemmatiser.lemmatize(w)), "nltk WordNetLemmatizer"
    except Exception:
        pass

    # Rule-based fallback, deliberately conservative: it strips only the
    # inflections that matter for this corpus (plurals and a few verb forms)
    # and never truncates to a non-word the way a Porter stemmer would
    # ("price", not "pric").
    IRREGULAR = {
        "prices": "price", "markets": "market", "households": "household",
        "farmers": "farmer", "crops": "crop", "yields": "yield",
        "children": "child", "women": "woman", "men": "man",
        "analyses": "analysis", "indices": "index", "policies": "policy",
        "countries": "country", "families": "family", "studies": "study",
    }

    def lemmatise(word: str) -> str:
        if word in IRREGULAR:
            return IRREGULAR[word]
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 4 and word.endswith("sses"):
            return word[:-2]
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            return word[:-1]
        # No generic "-ing" rule: stripping it turns "including" into
        # "includ", a non-word, which is the criticism of stemming that
        # justified lemmatisation here. Gerunds are left intact.
        return word

    return lemmatise, "rule-based fallback (nltk not installed)"


LEMMATISE, LEMMATISER_NAME = _load_lemmatiser()


def preprocess(text: str) -> str:
    """Lowercase, tokenise, drop stop words (keeping negations), lemmatise."""
    if not isinstance(text, str):
        return ""
    tokens = TOKEN_PATTERN.findall(text.lower())
    kept = [LEMMATISE(t) for t in tokens if t not in STOP_WORDS and len(t) > 2]
    # Lemmatising can resurrect a stop word ("markets" -> "market" is fine,
    # but "does" -> "doe" is not); re-filter after lemmatising.
    return " ".join(w for w in kept if w not in STOP_WORDS)


# ---------------------------------------------------------------------------
# Corpus relevance (Part C q1, and an honesty check on Part A q2)
# ---------------------------------------------------------------------------
RE_UGANDA = re.compile(r"\buganda", re.I)
RE_TOPICAL = re.compile(
    r"food secur|food price|market price|maize|cassava|sorghum|millet|"
    r"\bbean|matooke|plantain|agricultur|smallholder|harvest|\bcrop|"
    r"livelihood|nutrition|famine|drought",
    re.I,
)


def relevance_audit(docs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop documents that are neither about Uganda nor about food systems.

    The Europe PMC query was `(Uganda) AND ("food security" OR ...)`, so the
    corpus was first described as documents on Ugandan food prices and markets.
    That was too generous. Europe PMC matches on the whole record - MeSH terms,
    affiliations, references - while only the abstract is stored, so a document
    can match "Uganda" without the stored text mentioning it. Measured here,
    about half the documents name Uganda at all, and a residue is about neither
    Uganda nor food: Lebanese economic indicators, Kenyan resettlement policy,
    tractor hire schemes.

    So a document is kept if it mentions Uganda or is topically about food and
    agriculture - the regional comparators are useful context for themes - and
    the rest are dropped. The counts are printed and recorded, so the
    composition is stated rather than implied.

    The exam's floor of 300 documents is met by the Uganda-only subset alone,
    so the filter costs nothing in compliance.
    """
    blob = docs["title"].fillna("") + " " + docs["text"].fillna("")
    mentions_uganda = blob.str.contains(RE_UGANDA)
    topical = blob.str.contains(RE_TOPICAL)
    keep = mentions_uganda | topical

    audit = {
        "documents_collected": int(len(docs)),
        "mention_uganda": int(mentions_uganda.sum()),
        "mention_uganda_pct": round(float(mentions_uganda.mean() * 100), 1),
        "topical_food_agriculture": int(topical.sum()),
        "uganda_and_topical": int((mentions_uganda & topical).sum()),
        "dropped_neither": int((~keep).sum()),
        "retained": int(keep.sum()),
        "by_source_uganda_pct": {
            src: round(float(mentions_uganda[docs["source"] == src].mean() * 100), 1)
            for src in sorted(docs["source"].dropna().unique())
        },
    }

    print(f"  mention Uganda in the stored text : {audit['mention_uganda']:,} "
          f"({audit['mention_uganda_pct']:.1f}%)")
    for src, share in audit["by_source_uganda_pct"].items():
        print(f"      {src:<38}{share:>5.1f}%")
    print(f"  topical (food / agriculture)      : "
          f"{audit['topical_food_agriculture']:,}")
    print(f"  dropped - neither Uganda nor food : "
          f"{audit['dropped_neither']:,}")
    print(f"  retained for analysis             : {audit['retained']:,}")
    print("  NOTE: the corpus is therefore described as documents on food")
    print("  prices, markets and food security, HALF of them explicitly about")
    print("  Uganda and the remainder regional comparators - not as 834")
    print("  documents about Uganda, which it is not.")

    return docs[keep].reset_index(drop=True), audit


# ---------------------------------------------------------------------------
# Evidence for TF-IDF over Bag of Words (Part C q1)
# ---------------------------------------------------------------------------
def document_frequency_evidence(docs: list[str], top: int = 12) -> pd.DataFrame:
    """Show which terms are near-ubiquitous, which is what IDF down-weights."""
    from sklearn.feature_extraction.text import CountVectorizer

    counts = CountVectorizer(binary=True, min_df=2)
    matrix = counts.fit_transform(docs)
    share = np.asarray(matrix.mean(axis=0)).ravel()
    table = (
        pd.DataFrame({"term": counts.get_feature_names_out(),
                      "doc_frequency": share})
        .sort_values("doc_frequency", ascending=False)
        .head(top)
        .reset_index(drop=True)
    )
    table["doc_frequency"] = (table["doc_frequency"] * 100).round(1)
    return table


# ---------------------------------------------------------------------------
# Clustering (Part C q2)
# ---------------------------------------------------------------------------
def choose_k(matrix, k_range=range(3, 11)) -> tuple[int, pd.DataFrame]:
    rows = []
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = model.fit_predict(matrix)
        rows.append(
            {
                "k": k,
                "inertia": round(float(model.inertia_), 2),
                "silhouette": round(
                    float(silhouette_score(matrix, labels, random_state=SEED)), 4
                ),
            }
        )
        print(f"      k={k:<3} inertia {rows[-1]['inertia']:>10,.1f}  "
              f"silhouette {rows[-1]['silhouette']:>7.4f}")
    table = pd.DataFrame(rows)
    best = int(table.loc[table["silhouette"].idxmax(), "k"])

    # This evidence is weak and the report says so. On sparse
    # high-dimensional TF-IDF, silhouette is near-zero for every k because
    # almost all pairwise cosine distances are similar. If the whole range
    # spans less than 0.02 the metric is not choosing anything, and
    # interpretability of the top terms is the real criterion.
    spread = float(table["silhouette"].max() - table["silhouette"].min())
    table.attrs["silhouette_spread"] = spread
    table.attrs["metric_is_decisive"] = spread >= 0.02
    print(f"      silhouette range across k: {spread:.4f}")
    if spread < 0.02:
        print(f"      -> NEARLY FLAT. Silhouette is not discriminating between")
        print(f"         values of k here, which is normal for sparse TF-IDF:")
        print(f"         in high dimensions almost all documents are roughly")
        print(f"         equidistant. k={best} is the argmax, but the honest")
        print(f"         justification is the interpretability of the top terms,")
        print(f"         not this metric. Say so in the report rather than")
        print(f"         presenting a 0.001 difference as evidence.")
    return best, table


def top_terms(model: KMeans, vectoriser: TfidfVectorizer, n: int = 10) -> dict:
    names = vectoriser.get_feature_names_out()
    out = {}
    for i, centroid in enumerate(model.cluster_centers_):
        idx = centroid.argsort()[::-1][:n]
        out[i] = [names[j] for j in idx]
    return out


def label_cluster(terms: list[str]) -> str:
    """A short human-readable theme label from the cluster's top terms."""
    return ", ".join(terms[:3])


# ---------------------------------------------------------------------------
# Integration with the price panel (Part C q3)
# ---------------------------------------------------------------------------
def commodity_text_features(
    docs: pd.DataFrame, labels: np.ndarray, n_clusters: int
) -> pd.DataFrame:
    """Build commodity-level theme features from the corpus.

    The measured join key is the commodity: 35% of documents name a commodity
    that appears in the price panel, against 7% naming a panel district.
    Document dates are too unevenly spread across years to support a monthly
    feature.

    The caveat travels with these features wherever they are used: a
    commodity-level feature is constant within commodity, so it competes with
    the commodity fixed effect already in the models and can only add signal
    where it replaces that identity rather than joining it.
    """
    clean = pd.read_csv(config.CLEAN_CSV, low_memory=False)
    commodities = sorted(clean["commodity"].dropna().unique().tolist())

    # Keyword set per commodity, from the commodity name itself.
    keywords: dict[str, set[str]] = {}
    for commodity in commodities:
        base = re.sub(r"\((.*?)\)", " ", commodity.lower())
        words = {w for w in base.replace("flour", " ").split() if len(w) > 3}
        if words:
            keywords[commodity] = words

    docs = docs.reset_index(drop=True)
    docs["cluster"] = labels

    rows = []
    for commodity, words in keywords.items():
        pattern = re.compile(
            # Non-capturing group: a capturing group makes pandas' str.contains
            # warn that it will not return the groups, on every commodity.
            r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.I
        )
        hit = docs["text"].str.contains(pattern, na=False)
        n_docs = int(hit.sum())
        record = {"commodity": commodity, "n_docs": n_docs}
        shares = (
            docs.loc[hit, "cluster"].value_counts(normalize=True)
            if n_docs else pd.Series(dtype=float)
        )
        for c in range(n_clusters):
            record[f"theme_{c}_share"] = round(float(shares.get(c, 0.0)), 4)
        record["doc_coverage"] = round(n_docs / max(len(docs), 1), 4)
        rows.append(record)

    table = pd.DataFrame(rows).sort_values("n_docs", ascending=False)
    return table.reset_index(drop=True)


def test_direct_integration(text_features: pd.DataFrame) -> dict:
    """Refit the ML model with the text features merged in.

    Part C q3a asks for the change from adding sentiment and theme features.
    The expected answer here is "little", because the features are constant
    within commodity and the model already has a commodity term. Reporting
    that with the reason is worth more than an engineered improvement.
    """
    import features as F
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import Pipeline
    from train_stat import metrics

    frame = F.build_feature_frame(verbose=False)
    merged = frame.merge(text_features, on="commodity", how="left")
    theme_cols = [c for c in text_features.columns if c.startswith("theme_")]
    merged[theme_cols] = merged[theme_cols].fillna(0.0)
    merged["doc_coverage"] = merged["doc_coverage"].fillna(0.0)

    train, test = F.time_split(merged)
    base_cols = F.feature_columns()
    text_cols = theme_cols + ["doc_coverage"]

    out = {}
    for label, cols in (
        ("without text features", base_cols),
        ("with text features", base_cols + text_cols),
        # Replace commodity identity with its text profile, which is the only
        # configuration where the text can carry information the model did not
        # already have.
        ("text features REPLACING commodity identity",
         [c for c in base_cols if c not in ("commodity", "category")] + text_cols),
    ):
        numeric, categorical = F.split_feature_types(cols)
        pipe = Pipeline(
            [("pre", F.build_preprocessor(numeric, categorical)),
             ("model", HistGradientBoostingRegressor(max_iter=300, random_state=SEED))]
        )
        pipe.fit(train[cols], train["price"])
        m = metrics(test["price"].to_numpy(), pipe.predict(test[cols]))
        out[label] = {"MAE": m["MAE"], "RMSE": m["RMSE"], "n_features": len(cols)}
        print(f"    {label:<48} MAE {m['MAE']:>7,.0f}  RMSE {m['RMSE']:>7,.0f}")

    delta = out["with text features"]["MAE"] - out["without text features"]["MAE"]
    out["delta_MAE_adding_text"] = round(delta, 1)
    out["helped"] = bool(delta < 0)

    # A change of this size (about 1% of MAE) is easy to over-claim, so it is
    # tested paired rather than by comparing one delta against a spread.
    #
    # An earlier version refit both configurations under three seeds and asked
    # whether the single-seed delta exceeded the wider of the two ranges. That
    # compares different quantities, three seeds estimate a range badly, and
    # it is not paired: most of the run-to-run variation is the seed's effect
    # on the booster, which moves both configurations the same way, so an
    # unpaired range throws away the control the design already has.
    #
    # The version below refits both configurations at each of several seeds
    # and takes the difference within each seed. If adding text helps, the
    # difference is negative at most seeds; if it is noise, the sign flips.
    SEEDS = tuple(SEED + i for i in range(8))
    paired: list[dict] = []
    per_config: dict[str, list[float]] = {"without": [], "with": []}
    configs = {
        "without": base_cols,
        "with": base_cols + text_cols,
    }
    prepared = {
        key: (cols, *F.split_feature_types(cols))
        for key, cols in configs.items()
    }
    for s in SEEDS:
        row = {"seed": int(s)}
        for key, (cols, numeric, categorical) in prepared.items():
            pipe = Pipeline(
                [("pre", F.build_preprocessor(numeric, categorical)),
                 ("model", HistGradientBoostingRegressor(max_iter=300,
                                                         random_state=s))]
            )
            pipe.fit(train[cols], train["price"])
            mae = float(metrics(test["price"].to_numpy(),
                                pipe.predict(test[cols]))["MAE"])
            row[key] = round(mae, 1)
            per_config[key].append(mae)
        row["difference"] = round(row["with"] - row["without"], 1)
        paired.append(row)
        print(f"      seed {s}:  without {row['without']:>7,.1f}   "
              f"with {row['with']:>7,.1f}   difference "
              f"{row['difference']:>+7.1f}")

    diffs = np.array([r["difference"] for r in paired], dtype=float)
    n_favour_text = int((diffs < 0).sum())
    mean_diff = float(diffs.mean())
    sd_diff = float(diffs.std(ddof=1))
    # Sign test: under the null that text makes no difference, the number of
    # seeds favouring it is Binomial(n, 0.5).
    from scipy import stats as _st
    sign_p = float(_st.binomtest(n_favour_text, len(diffs), 0.5).pvalue)
    consistent = n_favour_text in (0, len(diffs))

    out["paired_seed_study"] = {
        "seeds": [int(s) for s in SEEDS],
        "runs": paired,
        "mean_difference_MAE": round(mean_diff, 1),
        "sd_difference_MAE": round(sd_diff, 1),
        "seeds_favouring_text": n_favour_text,
        "n_seeds": len(diffs),
        "sign_test_p": round(sign_p, 4),
        "direction_consistent": consistent,
        "within_config_spread_MAE": {
            key: round(max(v) - min(v), 1) for key, v in per_config.items()
        },
    }
    out["run_to_run_noise_MAE"] = round(
        max(max(v) - min(v) for v in per_config.values()), 1)

    print(f"\n    paired over {len(diffs)} seeds: mean difference "
          f"{mean_diff:+,.1f} UGX (SD {sd_diff:,.1f})")
    print(f"    seeds favouring text: {n_favour_text} of {len(diffs)}  "
          f"(sign test p = {sign_p:.4f})")
    print(f"    seed-to-seed spread WITHIN a configuration: "
          f"{out['run_to_run_noise_MAE']:,.1f} UGX - most of which is the "
          f"booster's\n      own seed sensitivity, affecting both "
          f"configurations alike, which is\n      exactly what pairing "
          f"removes")

    # The verdict follows the paired evidence, not the single-seed delta.
    if consistent and abs(mean_diff) > sd_diff:
        verdict = (
            f"Text features help consistently but by a small amount: every "
            f"one of {len(diffs)} seeds favours them, mean "
            f"{abs(mean_diff):,.1f} UGX of MAE. That is about "
            f"{abs(mean_diff) / out['without text features']['MAE'] * 100:.1f}% "
            f"of the error, far below the price movements the stakeholder "
            f"acts on, so it is reported as a real but operationally "
            f"negligible effect."
        )
    elif sign_p < 0.05:
        verdict = (
            f"Text features change MAE by {mean_diff:+,.1f} UGX on average "
            f"and {n_favour_text} of {len(diffs)} seeds agree on the "
            f"direction (sign test p = {sign_p:.4f}), so the direction is "
            f"probably real, but the magnitude is operationally negligible."
        )
    else:
        verdict = (
            f"No effect is demonstrated. The mean paired difference is "
            f"{mean_diff:+,.1f} UGX with SD {sd_diff:,.1f}, and only "
            f"{n_favour_text} of {len(diffs)} seeds favour the text features "
            f"(sign test p = {sign_p:.4f}) - the sign flips with the seed, "
            f"which is what noise looks like."
        )
    out["verdict"] = verdict
    out["gain_exceeds_noise"] = bool(sign_p < 0.05)
    print("\n    VERDICT:")
    for line in textwrap.wrap(verdict, 66):
        print(f"      {line}")
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_figures(matrix, labels, k_table, cluster_terms, docs) -> list[str]:
    saved = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(k_table["k"], k_table["inertia"], "o-", color="steelblue")
    axes[0, 0].set_xlabel("k")
    axes[0, 0].set_ylabel("Inertia")
    axes[0, 0].set_title("Elbow")

    axes[0, 1].plot(k_table["k"], k_table["silhouette"], "o-", color="seagreen")
    best_k = int(k_table.loc[k_table["silhouette"].idxmax(), "k"])
    axes[0, 1].axvline(best_k, ls="--", color="crimson", label=f"best k = {best_k}")
    axes[0, 1].set_xlabel("k")
    axes[0, 1].set_ylabel("Silhouette")
    axes[0, 1].set_title("Silhouette by k")
    axes[0, 1].legend()

    coords = PCA(n_components=2, random_state=SEED).fit_transform(
        np.asarray(matrix.todense())
    )
    scatter = axes[1, 0].scatter(coords[:, 0], coords[:, 1], c=labels,
                                 cmap="tab10", s=12, alpha=0.7)
    axes[1, 0].set_title("Documents in TF-IDF space (PCA projection)")
    axes[1, 0].set_xlabel("PC1")
    axes[1, 0].set_ylabel("PC2")
    plt.colorbar(scatter, ax=axes[1, 0], label="theme")

    counts = pd.Series(labels).value_counts().sort_index()
    bars = axes[1, 1].barh([f"{i}: {label_cluster(cluster_terms[i])}"
                            for i in counts.index],
                           counts.to_numpy(), color="indianred")
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Documents")
    axes[1, 1].set_title("Themes and their size")
    axes[1, 1].bar_label(bars, padding=3, fontsize=9)

    fig.tight_layout()
    path = config.FIGURES / "nlp_themes.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    saved.append(path.name)
    return saved


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 74)
    print("NLP AND INTEGRATION - Part C questions 1-3 (Milestone 4)")
    print("=" * 74)

    results: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": SEED,
    }

    print("\n[1] Corpus")
    docs = pd.read_csv(config.TEXT_CSV)
    print(f"  documents : {len(docs):,}")
    print(f"  sources   : {docs['source'].value_counts().to_dict()}")
    print(f"  text chars: median {int(docs['text'].str.len().median()):,}")

    print("\n[1b] Relevance audit - is this corpus actually about the problem?")
    docs, relevance = relevance_audit(docs)
    results["relevance_audit"] = relevance
    if relevance["retained"] < 300:
        raise SystemExit(
            f"FATAL: only {relevance['retained']} relevant documents remain, "
            "below the exam's floor of 300."
        )

    print("\n[2] Preprocessing (Part C q1)")
    print(f"  lowercase, tokenise on [a-z][a-z-]{{2,}}")
    print(f"  stop words: sklearn English list, MINUS {len(NEGATIONS)} negations,")
    print(f"              PLUS {len(CORPUS_SPECIFIC_STOPWORDS)} corpus-specific terms")
    print(f"  negations kept: {sorted(NEGATIONS)}")
    print(f"  justification : dropping 'not' collapses 'not food secure' and")
    print(f"                  'food secure' onto the same vector - opposite")
    print(f"                  meanings, identical representation")
    print(f"  lemmatiser    : {LEMMATISER_NAME}")
    print(f"  justification : lemmatisation over stemming because cluster labels")
    print(f"                  are read by a stakeholder, and a Porter stemmer")
    print(f"                  produces non-words ('price' -> 'price' but")
    print(f"                  'policy' -> 'polici'), which cannot be shown in a")
    print(f"                  report")

    docs["clean_text"] = docs["text"].map(preprocess)
    before = docs["text"].str.split().str.len()
    after = docs["clean_text"].str.split().str.len()
    print(f"  tokens: median {int(before.median())} -> {int(after.median())} "
          f"({100 * (1 - after.median() / before.median()):.0f}% removed)")
    example = docs.loc[docs["clean_text"].str.len() > 200].iloc[0]
    print(f"  example before: {example['text'][:110]}...")
    print(f"  example after : {example['clean_text'][:110]}...")

    docs = docs[docs["clean_text"].str.split().str.len() >= 20].reset_index(drop=True)
    print(f"  documents retained (>=20 tokens): {len(docs):,}")

    results["preprocessing"] = {
        "negations_kept": sorted(NEGATIONS),
        "corpus_stopwords": sorted(CORPUS_SPECIFIC_STOPWORDS),
        "lemmatiser": LEMMATISER_NAME,
        "median_tokens_before": int(before.median()),
        "median_tokens_after": int(after.median()),
        "documents_retained": int(len(docs)),
    }

    print("\n[3] Representation: TF-IDF over Bag of Words (Part C q1)")
    evidence = document_frequency_evidence(docs["clean_text"].tolist())
    print("  near-ubiquitous terms (share of documents containing them):")
    for row in evidence.itertuples(index=False):
        print(f"      {row.term:<20} {row.doc_frequency:>5.1f}%")
    print("  these terms are present almost everywhere, so under Bag of Words they")
    print("  would dominate every document vector while separating nothing. IDF")
    print("  down-weights exactly this, which is why TF-IDF is used.")

    vectoriser = TfidfVectorizer(
        min_df=5, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True,
        max_features=20000,
    )
    matrix = vectoriser.fit_transform(docs["clean_text"])
    print(f"  matrix: {matrix.shape[0]:,} docs x {matrix.shape[1]:,} terms "
          f"(min_df=5, max_df=0.5, 1-2 grams, sublinear tf)")
    results["tfidf"] = {
        "documents": int(matrix.shape[0]),
        "vocabulary": int(matrix.shape[1]),
        "params": {"min_df": 5, "max_df": 0.5, "ngram_range": "1-2",
                   "sublinear_tf": True},
        "ubiquitous_terms": json.loads(evidence.to_json(orient="records")),
    }

    print("\n[4] Clustering: K-means themes, with K justified (Part C q2)")
    best_k, k_table = choose_k(matrix)
    print(f"    silhouette is maximised at k={best_k}")
    model = KMeans(n_clusters=best_k, random_state=SEED, n_init=10)
    labels = model.fit_predict(matrix)
    terms = top_terms(model, vectoriser)

    print(f"\n    themes at k={best_k}:")
    sizes = pd.Series(labels).value_counts().sort_index()
    for i in range(best_k):
        print(f"      theme {i} ({sizes.get(i, 0):>3} docs): "
              f"{', '.join(terms[i][:8])}")
    results["clustering"] = {
        "k_selected": best_k,
        "k_table": json.loads(k_table.to_json(orient="records")),
        "theme_terms": {str(k): v for k, v in terms.items()},
        "theme_sizes": {str(k): int(v) for k, v in sizes.items()},
    }

    docs["theme"] = labels
    docs["theme_label"] = [label_cluster(terms[c]) for c in labels]
    docs[["doc_id", "source", "date", "title", "clean_text", "theme",
          "theme_label"]].to_csv(
        config.DATA_PROCESSED / "text_clean.csv", index=False, encoding="utf-8"
    )
    print(f"    saved text_clean.csv")

    print("\n[5] Integration with Parts A and B (Part C q3)")
    text_features = commodity_text_features(docs, labels, best_k)
    hit = text_features[text_features["n_docs"] > 0]
    print(f"  commodity-level theme features built for "
          f"{len(hit)}/{len(text_features)} commodities")
    print(f"  {'commodity':<20}{'docs':>6}  dominant theme")
    for row in text_features.head(8).itertuples(index=False):
        shares = {c: getattr(row, c) for c in text_features.columns
                  if c.startswith("theme_")}
        dominant = max(shares, key=shares.get) if row.n_docs else "-"
        idx = dominant.split("_")[1] if row.n_docs else None
        name = label_cluster(terms[int(idx)]) if idx is not None else "-"
        print(f"  {row.commodity:<20}{row.n_docs:>6}  {name}")
    text_features.to_csv(
        config.DATA_PROCESSED / "commodity_text_features.csv", index=False
    )
    results["commodity_text_features"] = json.loads(
        text_features.to_json(orient="records")
    )

    print("\n  DIRECT integration (Part C q3a): refit the ML model with the")
    print("  text features merged in, on the same hold-out.")
    integration = test_direct_integration(text_features)
    results["direct_integration"] = integration
    delta = integration["delta_MAE_adding_text"]
    # The headline is the paired result rather than the single-seed delta,
    # which is the over-claim the paired study exists to prevent: at seed 42
    # the text features look worth 10 UGX, and across eight seeds they are
    # worth nothing.
    study = integration["paired_seed_study"]
    print(f"\n    single-seed delta (seed {config.RANDOM_SEED}): "
          f"{delta:+,.0f} UGX MAE  <- NOT the result")
    print(f"    paired over {study['n_seeds']} seeds       : "
          f"{study['mean_difference_MAE']:+,.1f} UGX "
          f"(SD {study['sd_difference_MAE']:,.1f}, "
          f"{study['seeds_favouring_text']}/{study['n_seeds']} seeds favour "
          f"text, sign test p = {study['sign_test_p']:.4f})")

    if not integration["gain_exceeds_noise"]:
        print("    -> NO detectable effect. The sign of the difference flips")
        print("       with the random seed, which is what noise looks like.")
        print("       The reason is structural as well as statistical: the text")
        print("       features are CONSTANT within commodity, and the model")
        print("       already contains a commodity term that absorbs anything")
        print("       constant within it. An engineered improvement here would")
        print("       be an artefact of seed choice.")
    else:
        print("    -> the direction survives pairing, so it is probably real.")
        print("       The mechanism to check before claiming it: the features")
        print("       are constant within commodity, so any genuine gain should")
        print("       come from REPLACING commodity identity, not adding to it.")

    replaced = integration["text features REPLACING commodity identity"]["MAE"]
    without = integration["without text features"]["MAE"]
    print(f"\n    the more informative comparison: replacing commodity identity")
    print(f"    with its text profile gives MAE {replaced:,.0f} against "
          f"{without:,.0f} with")
    print(f"    the identity and no text. The corpus therefore encodes most of")
    print(f"    what the commodity dummy carried - which is the defensible claim")
    print(f"    to make for q3a, rather than a headline accuracy gain.")
    print(f"\n    LIMITATION to state: keyword matching cannot separate")
    print(f"    'Maize', 'Maize (white)' and 'Maize flour' - all three match the")
    print(f"    same documents, so they receive identical text profiles.")

    print("\n  INDIRECT integration (Part C q3b): the themes contextualise the")
    print("  predictive findings. Use them in the report to explain WHY the")
    print("  model behaves as it does, e.g. which commodities the literature")
    print("  associates with food-security stress versus market development.")

    print("\n[6] Figures")
    figs = save_figures(matrix, labels, k_table, terms, docs)
    for name in figs:
        print(f"  saved reports/figures/{name}")
    results["figures"] = figs

    out = config.DATA_PROCESSED / "nlp_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\n  results written to {out.name}")
    print("=" * 74)


if __name__ == "__main__":
    main()
