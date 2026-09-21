-- Truthified AI (TRF AI) — PostgreSQL schema v1.0
-- Principle: raw evidence is immutable; analysis is a separate, versioned,
-- replaceable layer. Re-running a model must never touch opinion_units.

CREATE TABLE products (
    product_id      TEXT PRIMARY KEY,          -- Amazon parent_asin
    canonical_title TEXT NOT NULL,
    brand           TEXT,
    category        TEXT NOT NULL,
    price           NUMERIC,
    avg_rating      REAL,                      -- baseline B1 for E6
    rating_number   INTEGER,
    embedding_id    TEXT,
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE product_aliases (
    id           BIGSERIAL PRIMARY KEY,
    product_id   TEXT REFERENCES products(product_id),
    alias        TEXT NOT NULL,
    source       TEXT NOT NULL,
    match_score  REAL,
    match_method TEXT,                         -- exact | cosine | llm_verified
    UNIQUE (product_id, alias, source)
);

CREATE TABLE opinion_units (
    id           TEXT PRIMARY KEY,             -- sha256(product_id|author_hash|timestamp)
    product_id   TEXT NOT NULL REFERENCES products(product_id),
    source       TEXT NOT NULL CHECK (source IN ('amazon','reddit','youtube')),
    text         TEXT NOT NULL,
    text_hash    TEXT NOT NULL,                -- exact-duplicate detection
    timestamp    TIMESTAMPTZ NOT NULL,         -- always UTC, always tz-aware
    author_hash  TEXT NOT NULL,                -- SHA-256; raw id never stored
    rating       REAL,                         -- NULL for reddit / youtube
    source_url   TEXT,                         -- evidence link for the dashboard
    collected_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE (product_id, author_hash, timestamp)
);
CREATE INDEX idx_ou_product_source ON opinion_units (product_id, source);
CREATE INDEX idx_ou_text_hash      ON opinion_units (text_hash);
CREATE INDEX idx_ou_author         ON opinion_units (author_hash);

CREATE TABLE unit_analysis (
    unit_id            TEXT PRIMARY KEY REFERENCES opinion_units(id) ON DELETE CASCADE,
    sentiment_label    TEXT,
    sentiment_scores   JSONB,                  -- JSONB, not TEXT: queryable
    aspect_polarities  JSONB,                  -- {"battery life": "negative", ...}
    fabrication_prob   REAL CHECK (fabrication_prob   BETWEEN 0 AND 1),
    promo_prob         REAL CHECK (promo_prob         BETWEEN 0 AND 1),
    is_disclosed       BOOLEAN DEFAULT FALSE,
    author_credibility REAL CHECK (author_credibility BETWEEN 0 AND 1),
    shap_top           JSONB,                  -- top-5 feature attributions
    embedding_id       TEXT,                   -- ChromaDB reference
    model_version      TEXT NOT NULL,
    analysed_at        TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_ua_fab ON unit_analysis (fabrication_prob);

CREATE TABLE author_profiles (
    author_hash            TEXT PRIMARY KEY,
    source                 TEXT NOT NULL,
    account_age_days       INTEGER,
    karma                  INTEGER,
    n_reviews              INTEGER,
    verified_purchase_rate REAL,
    rating_extremity       REAL,
    credibility_raw        REAL,
    credibility            REAL,               -- after shrinkage toward 0.5
    n_signals              INTEGER,            -- drives shrinkage strength
    updated_at             TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE source_distributions (
    id          BIGSERIAL PRIMARY KEY,
    product_id  TEXT NOT NULL REFERENCES products(product_id),
    source      TEXT NOT NULL,
    aspect      TEXT,                          -- NULL = overall distribution
    p_positive  REAL NOT NULL,
    p_neutral   REAL NOT NULL,
    p_negative  REAL NOT NULL,
    n_units     INTEGER NOT NULL,
    weight_sum  REAL NOT NULL,
    computed_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE (product_id, source, aspect)
);

CREATE TABLE weight_versions (
    id          SERIAL PRIMARY KEY,
    w1 REAL, w2 REAL, w3 REAL, w4 REAL, w5 REAL, w6 REAL,
    method      TEXT NOT NULL,                 -- entropy_bounded | equal | ahp
    corpus_hash TEXT NOT NULL,
    n_products  INTEGER NOT NULL,
    is_active   BOOLEAN DEFAULT FALSE,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE trust_scores (
    id                BIGSERIAL PRIMARY KEY,
    product_id        TEXT NOT NULL REFERENCES products(product_id),
    trust_score       REAL,                    -- NULL when refused
    ci_lower          REAL,
    ci_upper          REAL,
    f1 REAL, f2 REAL, f3 REAL, f4 REAL, f5 REAL, f6 REAL,
    factors_available TEXT[] NOT NULL,         -- e.g. {f1,f2,f3,f5,f6}
    weight_version_id INTEGER REFERENCES weight_versions(id),
    n_total           INTEGER NOT NULL,
    n_credible        INTEGER NOT NULL,
    n_eff             REAL,
    n_excluded_fab    INTEGER,
    n_excluded_promo  INTEGER,
    single_source     BOOLEAN DEFAULT FALSE,
    refused           BOOLEAN DEFAULT FALSE,
    refusal_reason    TEXT,
    computed_at       TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX idx_ts_product ON trust_scores (product_id, computed_at DESC);

CREATE TABLE annotations (
    id            BIGSERIAL PRIMARY KEY,
    target_type   TEXT NOT NULL,               -- unit | product
    target_id     TEXT NOT NULL,
    annotator     TEXT NOT NULL,
    trust_rating  INTEGER CHECK (trust_rating BETWEEN 1 AND 7),
    sentiment     TEXT,
    is_promo      BOOLEAN,
    is_disclosed  BOOLEAN,
    justification TEXT,
    created_at    TIMESTAMPTZ DEFAULT now(),
    UNIQUE (target_type, target_id, annotator)
);
