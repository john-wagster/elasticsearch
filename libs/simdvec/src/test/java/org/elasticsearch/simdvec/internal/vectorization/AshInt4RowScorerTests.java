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
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.store.NIOFSDirectory;
import org.elasticsearch.simdvec.AshInt4Row;
import org.elasticsearch.simdvec.AshScorer;
import org.elasticsearch.simdvec.BaseVectorizationTests;
import org.elasticsearch.simdvec.BulkMask;
import org.elasticsearch.simdvec.ScoringQuery;
import org.elasticsearch.xpack.searchablesnapshots.store.SearchableSnapshotDirectoryFactory;

import java.io.IOException;
import java.util.Arrays;
import java.util.List;

import static org.hamcrest.Matchers.closeTo;
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.instanceOf;

/**
 * Tests {@link AshInt4Row} packing and query quantization, and that the scalar and native {@link AshInt4RowScorer}s give, in
 * bulk, masked and one vector at a time, exactly the int8 dot product a scalar reference computes from the unpacked levels.
 */
public class AshInt4RowScorerTests extends BaseVectorizationTests {

    public enum DirectoryType {
        NIOFS,
        MMAP,
        SNAP
    }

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
     * and checks every tier against the reference, and that each consumes exactly the bytes of the vectors.
     */
    public void testScoresMatchReference() throws IOException {
        int nDims = randomIntBetween(1, 1100);
        int numVectors = randomIntBetween(1, 100);
        int rowBytes = AshInt4Row.rowBytes(nDims);
        byte[] levels = new byte[numVectors * nDims];
        for (int i = 0; i < levels.length; i++) {
            levels[i] = (byte) randomIntBetween(0, 15);
        }
        float[] query = new float[nDims];
        for (int j = 0; j < nDims; j++) {
            query[j] = (float) random().nextGaussian();
        }
        AshInt4Row.Query int8Query = AshInt4Row.buildQuery(query, nDims);
        byte[] q8 = int8Query.q8().bytes();

        try (Directory dir = newParametrizedDirectory()) {
            try (IndexOutput out = dir.createOutput("rows.bin", IOContext.DEFAULT)) {
                byte[] row = new byte[rowBytes];
                for (int i = 0; i < numVectors; i++) {
                    AshInt4Row.packRow(levels, i * nDims, nDims, row, 0);
                    out.writeBytes(row, 0, rowBytes);
                }
                CodecUtil.writeFooter(out);
            }
            try (IndexInput in = dir.openInput("rows.bin", IOContext.DEFAULT)) {
                var providers = List.of(defaultProvider(), panamaProvider(), nativeProvider());
                for (int t = 0; t < providers.size(); t++) {
                    IndexInput input = in.clone();
                    AshScorer<ScoringQuery> scorer = providers.get(t).getVectorScorerFactory().newAshInt4RowScorer(input, nDims);
                    if (t == providers.size() - 1 && NativeAshInt4RowScorer.supports(input)) {
                        assertThat(scorer, instanceOf(NativeAshInt4RowScorer.class));
                    }
                    float[] scores = new float[32];
                    for (int start = 0; start < numVectors;) {
                        int count = Math.min(randomIntBetween(1, 32), numVectors - start);
                        int mask = BulkMask.all(count);
                        switch (randomIntBetween(0, 2)) {
                            case 0 -> scorer.scoreBulk(int8Query.q8(), count, scores);
                            case 1 -> {
                                mask = randomIntBetween(1, Integer.MAX_VALUE) & BulkMask.all(count);
                                scorer.scoreBulkMasked(int8Query.q8(), mask, scores, count);
                            }
                            case 2 -> {
                                for (int i = 0; i < count; i++) {
                                    scores[i] = scorer.score(int8Query.q8());
                                }
                            }
                            default -> throw new AssertionError();
                        }
                        for (int i = 0; i < count; i++) {
                            if (BulkMask.isSelected(mask, i)) {
                                long expected = referenceDot(levels, (start + i) * nDims, nDims, q8);
                                assertThat(scorer + " vector " + (start + i), (long) scores[i], equalTo(expected));
                            }
                        }
                        start += count;
                    }
                    assertThat(input.getFilePointer(), equalTo((long) numVectors * rowBytes));
                }
            }
        }
    }

    /** The int8 dot product maps back to the query's dot product with the centered levels to within the query rounding. */
    public void testQueryApproximatesDotProduct() {
        int nDims = randomIntBetween(1, 1100);
        float[] query = new float[nDims];
        byte[] levels = new byte[nDims];
        double exact = 0;
        for (int j = 0; j < nDims; j++) {
            query[j] = (float) random().nextGaussian();
            levels[j] = (byte) randomIntBetween(0, 15);
            exact += query[j] * (levels[j] - 7.5);
        }
        AshInt4Row.Query int8Query = AshInt4Row.buildQuery(query, nDims);
        long raw = referenceDot(levels, 0, nDims, int8Query.q8().bytes());
        // each query value is rounded by at most half a step, and multiplies a level of at most 15
        assertThat((double) int8Query.dotProduct(raw), closeTo(exact, nDims * 0.5 * int8Query.scale() * 15 + 1e-2));
    }

    private static long referenceDot(byte[] levels, int offset, int nDims, byte[] q8) {
        long sum = 0;
        for (int j = 0; j < nDims; j++) {
            sum += (long) q8[j] * levels[offset + j];
        }
        return sum;
    }

    private Directory newParametrizedDirectory() throws IOException {
        return switch (directoryType) {
            case NIOFS -> new NIOFSDirectory(createTempDir());
            case MMAP -> new MMapDirectory(createTempDir());
            case SNAP -> SearchableSnapshotDirectoryFactory.newDirectory(createTempDir());
        };
    }
}
