/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.index.codec.vectors.diskbbq;

import org.elasticsearch.simdvec.AshFastScan;
import org.elasticsearch.simdvec.AshInt4Row;

/**
 * How ASH document codes are laid out and scored. It decides the on-disk layout of the codes and of their corrections, so
 * the writer records the one it used per field and the reader scores each segment accordingly.
 */
public enum AshScoring {
    /**
     * Codes as bit planes per vector, scored against a query quantized to {@link IvfSegmentConfig.AshConfig#queryBitsPerDim()}
     * bits with AND + popcount. Supports every document bit width.
     */
    BITPLANE((byte) 0),
    /**
     * Codes scored against a more precise query in a layout that needs no per-vector sum of levels: 1 and 2 bit codes in the
     * {@link AshFastScan} block layout, scored by per-query lookup tables, and 4 bit codes in the {@link AshInt4Row} layout,
     * scored against an int8 query. Other bit widths fall back to {@link #BITPLANE}, see {@link #forBitsPerDim}.
     */
    LUT((byte) 1);

    private final byte id;

    AshScoring(byte id) {
        this.id = id;
    }

    public byte id() {
        return id;
    }

    public static AshScoring fromId(byte id) {
        for (AshScoring scoring : values()) {
            if (scoring.id == id) {
                return scoring;
            }
        }
        throw new IllegalArgumentException("unknown ASH scoring id [" + id + "]");
    }

    /** Returns the scoring codes of {@code bitsPerDim} bits are written with when this one is configured. */
    public AshScoring forBitsPerDim(int bitsPerDim) {
        return switch (this) {
            case BITPLANE -> BITPLANE;
            case LUT -> AshFastScan.supportsBitsPerDim(bitsPerDim) || bitsPerDim == AshInt4Row.BITS_PER_DIM ? LUT : BITPLANE;
        };
    }
}
