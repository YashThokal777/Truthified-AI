"""
f3's input: which opinion units came from a video the creator DECLARED as paid.

WHY THIS IS NOT `promo_prob`, AND THE DISTINCTION IS LOAD-BEARING

    `promo_prob` means "this TEXT reads as promotional". `video_sponsored` means
    "the VIDEO this comment sits under was declared a paid promotion". They are
    different claims about different objects, and collapsing them into one field
    would do two wrong things at once:

      - `credible_subset` drops any unit with `promo_prob > TAU_PROMO`, so
        marking sponsored-video comments that way would EVICT them from f2, f4,
        f5 and f6. Excluding them may well be right, but it changes every
        existing f4 number and is a separate decision from building f3.
      - It would then also defeat f3 itself. f3 measured over the credible
        subset, with the sponsored units already removed from it, returns 1.0
        for every product. That is exactly the trap `f1_authenticity`'s
        docstring names: drop the suspicious units first and the factor that
        measures their share becomes meaningless. f1 computes over ALL units,
        and f3 now does too.

    A viewer commenting under a sponsored video is not themselves sponsored.
    What is compromised is the SAMPLING FRAME: the audience under an
    advertisement is self-selected and primed, so the opinion mass drawn from
    that video is weaker evidence about the product. That is what f3 scores.

WHY THE DISCLOSURE EXEMPTION DOES NOT APPLY HERE

    The spec exempts disclosed promotion -- `sigma = P(promo) * (1 - disclosed)`
    -- on the reasoning that "the reader can discount it themselves". That
    exemption is about a unit whose OWN AUTHOR disclosed. Here the disclosure
    belongs to the video's creator, not to the comment's author. The commenter
    disclosed nothing, and their sentiment is still measured under an ad.

    Applying the exemption literally would be self-defeating in any case: the
    declaration IS our detector, so `disclosed = 1` exactly when we detect
    sponsorship, `sigma` collapses to 0, and f3 is 1.0 everywhere. `is_disclosed`
    is therefore left alone by this module.

COVERAGE, which must travel with any f3 built on this
    `hasPaidProductPlacement` is SELF-DECLARED. Creators who take money and do
    not tick the box are invisible, so this under-counts. Safe direction -- no
    sponsorship is ever invented -- but a high f3 means "no DECLARED
    sponsorship", never "no sponsorship". The description-regex alternative was
    measured and is unusable; see src/collect/youtube_video_meta.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from src.collect.youtube_video_meta import load_video_cache, video_id_from_url


def apply_sponsorship(units: Sequence, cache: Optional[dict] = None,
                      path: Optional[Path] = None) -> int:
    """
    Set `video_sponsored` on YouTube units from the declared paid-promotion flag.

    Applied as a SEPARATE STEP by the caller, like credibility.apply_credibility
    and fake_detect.apply_fabrication -- so "did a real sponsorship signal reach
    f3?" is answerable by looking at the pipeline rather than being a hidden
    default inside compute_trust_score.

    Values:
        True   the video declared paid product placement
        False  the video is cached and declared nothing
        None   left unset -- not a YouTube unit, no video id, video not cached,
               or the API did not return the part. f3 skips these rather than
               reading them as clean, because "never asked" is not "not
               sponsored".

    Returns how many units were given a non-None value. Existing values are
    never overwritten.
    """
    cache = load_video_cache(path) if cache is None else cache
    if not cache:
        return 0
    n = 0
    for u in units:
        if getattr(u, "source", None) != "youtube":
            continue
        if getattr(u, "video_sponsored", None) is not None:
            continue
        vid = video_id_from_url(getattr(u, "source_url", None))
        if not vid:
            continue
        rec = cache.get(vid)
        if not rec or not rec.get("ppd_present"):
            continue
        flag = rec.get("has_paid_product_placement")
        if flag is None:
            continue
        try:
            u.video_sponsored = bool(flag)
        except AttributeError:  # frozen/immutable objects
            continue
        n += 1
    return n


F3_PROVENANCE = (
    "f3 from YouTube paidProductPlacementDetails.hasPaidProductPlacement, the "
    "creator's own declaration of paid promotion, joined to comments by video "
    "id. GROUND TRUTH, NOT A CLASSIFIER -- but SELF-DECLARED, so it under-counts: "
    "a high f3 means 'no DECLARED sponsorship', not 'no sponsorship'. Scoped to "
    "YouTube because Amazon's incentivised-review population was removed by "
    "platform policy in 2016. The description-regex alternative was measured and "
    "rejected: it matches 47% of descriptions on affiliate boilerplate and its "
    "disclosure hits are negations ('I am in no way sponsored by Logitech')."
)
