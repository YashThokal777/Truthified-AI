"""
Tests for the f5 pooling diagnostic.

The claim this tool makes is strong -- "f5 is partly measuring when the corpus
was collected" -- so the arithmetic behind it has to be pinned. The key property
is superadditivity detection: pooling two streams that are each individually
regular must be flagged, because burstiness cannot legitimately appear from
combining two smooth streams.
"""

from datetime import datetime, timedelta, timezone

from src.eval.diagnose_f5 import MIN_STAMPS, diagnose, f5_penalty


def _regular(start: datetime, n: int, days: float = 7.0) -> list[datetime]:
    """Evenly spaced timestamps -- burstiness near -1 (perfectly regular)."""
    return [start + timedelta(days=days * i) for i in range(n)]


def _clustered(start: datetime, n: int, hours: float = 2.0) -> list[datetime]:
    """Tightly packed timestamps -- a genuine burst."""
    return [start + timedelta(hours=hours * i) for i in range(n)]


BASE = datetime(2023, 1, 1, tzinfo=timezone.utc)


class TestF5Penalty:
    def test_too_few_stamps_returns_none(self):
        assert f5_penalty(_regular(BASE, MIN_STAMPS - 1)) is None

    def test_regular_arrival_has_low_penalty(self):
        p = f5_penalty(_regular(BASE, 40))
        assert p is not None
        assert p < 0.3, "evenly spaced arrival should barely be penalised"

    def test_penalty_is_bounded(self):
        for stamps in (_regular(BASE, 40), _clustered(BASE, 40)):
            p = f5_penalty(stamps)
            assert p is None or 0.0 <= p <= 1.0


class TestSuperadditivity:
    def test_two_separated_regular_streams_are_flagged(self):
        """
        The core case. Each source is individually regular, so neither has any
        burstiness of its own. Pooling them across a multi-year gap must show
        up as inflation -- that gap is a collection artefact, not a campaign.
        """
        by_product = {
            "P1": {
                "amazon": _regular(BASE, 30),                       # 2023
                "youtube": _regular(BASE + timedelta(days=1500), 30),  # ~2027
            }
        }
        d = diagnose(by_product)
        assert d["n_products"] == 1
        row = d["rows"][0]
        assert row["inflation_vs_mean"] > 0.2, (
            "pooling two separated regular streams must register as inflation"
        )
        assert d["n_inflated_vs_mean"] == 1

    def test_overlapping_streams_are_not_flagged(self):
        """
        The control. Two regular streams over the SAME window, offset by half a
        period, interleave into a perfectly uniform stream -- so there is
        genuinely nothing to find. A tool that fires here would be flagging any
        two-source product rather than the separated-window case it targets.
        """
        by_product = {
            "P1": {
                "amazon": _regular(BASE, 30, days=7),
                "youtube": _regular(BASE + timedelta(days=3.5), 30, days=7),
            }
        }
        d = diagnose(by_product)
        row = d["rows"][0]
        assert row["inflation_vs_mean"] < 0.05, (
            "co-temporal streams interleaving uniformly must not look superadditive"
        )

    def test_partial_offset_inflates_less_than_full_separation(self):
        """
        The honest middle case, worth pinning because it bounds the claim.

        Interleaving at an offset that is NOT half a period does perturb the gap
        structure -- offsetting by 3 of 7 days yields alternating 3/4-day gaps,
        which is measurably less regular than either source alone. That is real,
        not an artefact of the diagnostic.

        What must hold is that this effect is much smaller than genuine window
        separation, otherwise the diagnostic cannot distinguish "two sources
        sampled at different phases" from "two sources sampled years apart".
        """
        partial = diagnose({"P1": {
            "amazon": _regular(BASE, 30, days=7),
            "youtube": _regular(BASE + timedelta(days=3), 30, days=7),
        }})["rows"][0]["inflation_vs_mean"]

        separated = diagnose({"P1": {
            "amazon": _regular(BASE, 30),
            "youtube": _regular(BASE + timedelta(days=1500), 30),
        }})["rows"][0]["inflation_vs_mean"]

        assert separated > partial * 2, (
            f"window separation ({separated:.3f}) must dominate phase offset "
            f"({partial:.3f}) for the diagnostic to mean anything"
        )

    def test_single_source_product_is_skipped(self):
        """Pooling cannot distort what was never pooled."""
        d = diagnose({"P1": {"amazon": _regular(BASE, 30)}})
        assert d["n_products"] == 0

    def test_thin_source_is_skipped_not_counted(self):
        d = diagnose({
            "P1": {
                "amazon": _regular(BASE, 30),
                "youtube": _regular(BASE, MIN_STAMPS - 1),
            }
        })
        assert d["n_products"] == 0, "a source below MIN_STAMPS leaves one usable source"


class TestReportedFields:
    def _two_source(self):
        return {
            "P1": {
                "amazon": _regular(BASE, 30),
                "youtube": _regular(BASE + timedelta(days=1500), 30),
            },
            "P2": {
                "amazon": _regular(BASE, 25),
                "youtube": _regular(BASE + timedelta(days=1200), 25),
            },
        }

    def test_both_inflation_bases_present(self):
        """
        Two comparisons are reported on purpose. `vs_worst` is conservative and
        can hide the effect when one source is independently bursty; `vs_mean`
        is the superadditivity test. Dropping either invites the wrong verdict.
        """
        d = diagnose(self._two_source())
        for key in ("inflation_vs_mean_mean", "inflation_vs_worst_mean",
                    "n_inflated_vs_mean", "n_inflated_vs_worst"):
            assert key in d

    def test_vs_mean_is_never_below_vs_worst(self):
        d = diagnose(self._two_source())
        for r in d["rows"]:
            assert r["inflation_vs_mean"] >= r["inflation_vs_worst"] - 1e-9

    def test_per_source_burstiness_reported(self):
        d = diagnose(self._two_source())
        assert set(d["burstiness_by_source"]) == {"amazon", "youtube"}
        assert d["burstiness_by_source"]["amazon"]["n"] == 2

    def test_rows_sorted_by_inflation(self):
        d = diagnose(self._two_source())
        infl = [r["inflation_vs_mean"] for r in d["rows"]]
        assert infl == sorted(infl, reverse=True)

    def test_product_filter_applies(self):
        d = diagnose(self._two_source(), product_ids={"P1"})
        assert d["n_products"] == 1
        assert d["rows"][0]["product_id"] == "P1"

    def test_empty_input_is_safe(self):
        d = diagnose({})
        assert d["n_products"] == 0
        assert d["rows"] == []
