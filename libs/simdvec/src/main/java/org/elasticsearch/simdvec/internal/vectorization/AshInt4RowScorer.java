/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec.internal.vectorization;

import org.apache.lucene.store.IndexInput;
import org.elasticsearch.simdvec.AshInt4Row;
import org.elasticsearch.simdvec.AshScorer;
import org.elasticsearch.simdvec.BulkMask;
import org.elasticsearch.simdvec.ScoringQuery;
import org.elasticsearch.simdvec.internal.HeapBufferScratch;

import java.io.IOException;

/**
 * Scores 4-bit ASH codes in the {@link AshInt4Row} layout against an int8 query, returning {@code sum_j q8[j] * level[j]}.
 * This is the scalar implementation; {@link NativeAshInt4RowScorer} uses native kernels.
 */
public class AshInt4RowScorer implements AshScorer<ScoringQuery> {

    protected final IndexInput in;
    protected final int paddedDims;
    protected final int rowBytes;
    private final HeapBufferScratch heapScratch = new HeapBufferScratch();

    public AshInt4RowScorer(IndexInput in, int nDims) {
        this.in = in;
        this.paddedDims = AshInt4Row.paddedDims(nDims);
        this.rowBytes = AshInt4Row.rowBytes(nDims);
    }

    @Override
    public float score(ScoringQuery query) throws IOException {
        assert query.bytes().length == paddedDims : "query of " + query.bytes().length + " bytes for " + paddedDims + " dims";
        byte[] row = heapScratch.apply(rowBytes);
        in.readBytes(row, 0, rowBytes);
        return dot(query.bytes(), row, 0);
    }

    private int dot(byte[] q, byte[] rows, int offset) {
        int sum = 0;
        for (int chunk = 0; chunk < paddedDims; chunk += 128) {
            int half = Math.min(128, paddedDims - chunk) / 2;
            for (int i = 0; i < half; i++) {
                int b = rows[offset + chunk / 2 + i] & 0xFF;
                sum += q[chunk + i] * (b & 0x0F) + q[chunk + half + i] * (b >>> 4);
            }
        }
        return sum;
    }

    @Override
    public void scoreBulk(ScoringQuery query, int blockSize, float[] scores) throws IOException {
        assert query.bytes().length == paddedDims : "query of " + query.bytes().length + " bytes for " + paddedDims + " dims";
        byte[] rows = heapScratch.apply(blockSize * rowBytes);
        in.readBytes(rows, 0, blockSize * rowBytes);
        for (int i = 0; i < blockSize; i++) {
            scores[i] = dot(query.bytes(), rows, i * rowBytes);
        }
    }

    @Override
    public void scoreBulkMasked(ScoringQuery query, int mask, float[] scores, int blockSize) throws IOException {
        assert BulkMask.validate(mask, blockSize);
        assert query.bytes().length == paddedDims : "query of " + query.bytes().length + " bytes for " + paddedDims + " dims";
        byte[] rows = heapScratch.apply(blockSize * rowBytes);
        in.readBytes(rows, 0, blockSize * rowBytes);
        for (int i = 0; i < blockSize; i++) {
            if (BulkMask.isSelected(mask, i)) {
                scores[i] = dot(query.bytes(), rows, i * rowBytes);
            }
        }
    }
}
