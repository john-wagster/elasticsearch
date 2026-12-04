/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec.internal.vectorization;

import com.carrotsearch.randomizedtesting.annotations.ParametersFactory;

import org.apache.lucene.codecs.CodecUtil;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.IndexOutput;
import org.elasticsearch.simdvec.AshInt4Row;
import org.elasticsearch.simdvec.AshInt4RowTests;
import org.elasticsearch.simdvec.AshScorer;
import org.elasticsearch.simdvec.BaseVectorizationTests;
import org.elasticsearch.simdvec.BulkMask;
import org.elasticsearch.simdvec.ScoringQuery;

import java.io.IOException;
import java.util.Arrays;

import static org.elasticsearch.index.codec.vectors.VectorTestUtils.randomFloatVector;
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.instanceOf;

/**
 * Tests that the scalar and native {@link AshInt4RowScorer}s give, for rows packed by {@link AshInt4Row}, in bulk, masked and
 * one vector at a time, exactly the int8 dot product a scalar reference computes from the unpacked levels.
 */
public class AshInt4RowScorerTests extends BaseVectorizationTests {

    /** The most vectors a {@link BulkMask} can select from, so the largest bulk scored at once. */
    private static final int MAX_BULK_SIZE = Integer.SIZE;

    private final DirectoryType directoryType;

    public AshInt4RowScorerTests(DirectoryType directoryType) {
        this.directoryType = directoryType;
    }

    @ParametersFactory
    public static Iterable<Object[]> parametersFactory() {
        return () -> Arrays.stream(DirectoryType.values()).map(d -> new Object[] { d }).iterator();
    }

    /**
     * Writes vectors whose dimensions are not always a multiple of 128 (so final 64-dimension chunks and padding are covered)
     * and checks the scalar and native scorers against the reference, and that each consumes exactly the bytes of the vectors.
     */
    public void testScoresMatchReference() throws IOException {
        int nDims = randomIntBetween(1, 1100);
        int numVectors = randomIntBetween(1, 100);
        int rowBytes = AshInt4Row.rowBytes(nDims);
        byte[] levels = AshInt4RowTests.randomLevels(numVectors * nDims);
        AshInt4Row.Query int8Query = AshInt4Row.buildQuery(randomFloatVector(nDims), nDims);

        try (Directory dir = newParametrizedDirectory(directoryType)) {
            try (IndexOutput out = dir.createOutput("rows.bin", IOContext.DEFAULT)) {
                byte[] row = new byte[rowBytes];
                for (int i = 0; i < numVectors; i++) {
                    AshInt4Row.packRow(levels, i * nDims, nDims, row, 0);
                    out.writeBytes(row, 0, rowBytes);
                }
                CodecUtil.writeFooter(out);
            }
            try (IndexInput in = dir.openInput("rows.bin", IOContext.DEFAULT)) {
                IndexInput nativeInput = in.clone();
                AshScorer<ScoringQuery> nativeScorer = nativeProvider().getVectorScorerFactory().newAshInt4RowScorer(nativeInput, nDims);
                if (NativeAshInt4RowScorer.supports(nativeInput)) {
                    assertThat(nativeScorer, instanceOf(NativeAshInt4RowScorer.class));
                }
                assertScoresMatchReference(nativeScorer, nativeInput, int8Query.q8(), levels, nDims, numVectors);
                IndexInput scalarInput = in.clone();
                AshScorer<ScoringQuery> scalarScorer = new AshInt4RowScorer(scalarInput, nDims);
                assertScoresMatchReference(scalarScorer, scalarInput, int8Query.q8(), levels, nDims, numVectors);
            }
        }
    }

    private static void assertScoresMatchReference(
        AshScorer<ScoringQuery> scorer,
        IndexInput input,
        ScoringQuery q8,
        byte[] levels,
        int nDims,
        int numVectors
    ) throws IOException {
        String name = scorer.getClass().getSimpleName();
        float[] scores = new float[MAX_BULK_SIZE];
        for (int start = 0; start < numVectors;) {
            int count = Math.min(randomIntBetween(1, MAX_BULK_SIZE), numVectors - start);
            int mask = BulkMask.all(count);
            switch (randomIntBetween(0, 2)) {
                case 0 -> scorer.scoreBulk(q8, count, scores);
                case 1 -> {
                    mask &= randomInt();
                    scorer.scoreBulkMasked(q8, mask, scores, count);
                }
                case 2 -> {
                    for (int i = 0; i < count; i++) {
                        scores[i] = scorer.score(q8);
                    }
                }
                default -> throw new AssertionError();
            }
            for (int i = 0; i < count; i++) {
                if (BulkMask.isSelected(mask, i)) {
                    long expected = AshInt4RowTests.referenceDot(levels, (start + i) * nDims, nDims, q8.bytes());
                    assertThat(name + " vector " + (start + i), (long) scores[i], equalTo(expected));
                }
            }
            start += count;
        }
        assertThat(name, input.getFilePointer(), equalTo((long) numVectors * AshInt4Row.rowBytes(nDims)));
    }
}
