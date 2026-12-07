CREATE TABLE IF NOT EXISTS drawings (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    prompt TEXT NOT NULL,
    model TEXT NOT NULL,
    grid_size INTEGER NOT NULL,
    strokes JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS drawings_created_at_idx
    ON drawings(created_at DESC);
