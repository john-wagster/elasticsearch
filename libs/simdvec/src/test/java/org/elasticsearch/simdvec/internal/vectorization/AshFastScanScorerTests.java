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
import org.elasticsearch.common.util.ArrayUtils;
import org.elasticsearch.simdvec.AshFastScan;
import org.elasticsearch.simdvec.AshScorer;
import org.elasticsearch.simdvec.BaseVectorizationTests;
import org.elasticsearch.simdvec.BulkMask;
import org.elasticsearch.simdvec.ScoringQuery;

import java.io.IOException;
import java.util.Arrays;
import java.util.List;

import static org.hamcrest.Matchers.closeTo;
import static org.hamcrest.Matchers.equalTo;
import static org.hamcrest.Matchers.instanceOf;

/**
 * Tests {@link AshFastScan} packing and tables, and that the scalar and native {@link AshFastScanScorer}s give, for full and
 * tail blocks, exactly the sum of table entries a scalar reference computes from the unpacked levels.
 */
public class AshFastScanScorerTests extends BaseVectorizationTests {

    /** How many pairs of groups the native kernels add up in 16-bit lanes before widening the sums. */
    private static final int KERNEL_FLUSH_PAIRS = 256;

    private final DirectoryType directoryType;
    private final int bitsPerDim;

    public AshFastScanScorerTests(DirectoryType directoryType, int bitsPerDim) {
        this.directoryType = directoryType;
        this.bitsPerDim = bitsPerDim;
    }

    @ParametersFactory
    public static Iterable<Object[]> parametersFactory() {
        return () -> List.of(1, 2)
            .stream()
            .flatMap(bits -> Arrays.stream(DirectoryType.values()).map(d -> ArrayUtils.prepend(d, new Object[] { bits })))
            .iterator();
    }

    /**
     * Writes a posting list of full blocks and a tail block, with random dimensions that often leave the last group or pair
     * partly padded, and checks every provider against the reference, in bulk and masked, and that each consumes exactly the
     * bytes of the blocks. The native kernels sum table entries in 16 bits and widen the sums every
     * {@link #KERNEL_FLUSH_PAIRS} pairs, so some vectors span several flushes, some with every entry at its maximum.
     */
    public void testScoresMatchReference() throws IOException {
        int nDims = randomBoolean()
            ? randomIntBetween(1, 600)
            : randomIntBetween((KERNEL_FLUSH_PAIRS + 1) * 8 / bitsPerDim, (2 * KERNEL_FLUSH_PAIRS + 20) * 8 / bitsPerDim);
        int numVectors = AshFastScan.BLOCK_SIZE * randomIntBetween(0, 3) + randomIntBetween(1, AshFastScan.BLOCK_SIZE);
        int pairs = AshFastScan.pairs(nDims, bitsPerDim);
        byte[] levels = new byte[numVectors * nDims];
        for (int i = 0; i < levels.length; i++) {
            levels[i] = (byte) randomIntBetween(0, (1 << bitsPerDim) - 1);
        }
        float[] query = new float[nDims];
        for (int j = 0; j < nDims; j++) {
            query[j] = (float) random().nextGaussian();
        }
        AshFastScan.Query fastScanQuery = AshFastScan.buildQuery(query, nDims, bitsPerDim);
        assertThat(fastScanQuery.tables().bytes().length, equalTo(pairs * AshFastScan.TABLE_BYTES_PER_PAIR));
        // tables of only the largest entries give the largest sums the 16-bit lanes ever hold
        ScoringQuery scoringQuery = randomBoolean() ? fastScanQuery.tables() : maxEntryTables(pairs);
        byte[] tables = scoringQuery.bytes();

        try (Directory dir = newParametrizedDirectory(directoryType)) {
            try (IndexOutput out = dir.createOutput("fastscan.bin", IOContext.DEFAULT)) {
                byte[] block = new byte[AshFastScan.BLOCK_SIZE * pairs];
                for (int start = 0; start < numVectors; start += AshFastScan.BLOCK_SIZE) {
                    int count = Math.min(AshFastScan.BLOCK_SIZE, numVectors - start);
                    byte[] blockLevels = Arrays.copyOfRange(levels, start * nDims, (start + count) * nDims);
                    AshFastScan.packBlock(blockLevels, count, nDims, bitsPerDim, block);
                    out.writeBytes(block, 0, count * pairs);
                }
                CodecUtil.writeFooter(out);
            }
            try (IndexInput in = dir.openInput("fastscan.bin", IOContext.DEFAULT)) {
                var nativeProvider = nativeProvider();
                for (var provider : List.of(defaultProvider(), panamaProvider(), nativeProvider)) {
                    IndexInput input = in.clone();
                    AshScorer<ScoringQuery> scorer = provider.getVectorScorerFactory().newAshFastScanScorer(input, nDims, bitsPerDim);
                    if (provider == nativeProvider && NativeAshFastScanScorer.supports(input)) {
                        assertThat(scorer, instanceOf(NativeAshFastScanScorer.class));
                    }
                    expectThrows(UnsupportedOperationException.class, () -> scorer.score(scoringQuery));
                    float[] scores = new float[AshFastScan.BLOCK_SIZE];
                    for (int start = 0; start < numVectors; start += AshFastScan.BLOCK_SIZE) {
                        int count = Math.min(AshFastScan.BLOCK_SIZE, numVectors - start);
                        int mask = BulkMask.all(count);
                        if (randomBoolean()) {
                            scorer.scoreBulk(scoringQuery, count, scores);
                        } else {
                            mask &= randomInt();
                            scorer.scoreBulkMasked(scoringQuery, mask, scores, count);
                        }
                        for (int i = 0; i < count; i++) {
                            if (BulkMask.isSelected(mask, i)) {
                                long expected = referenceSum(levels, (start + i) * nDims, nDims, tables);
                                assertThat(scorer + " vector " + (start + i), (long) scores[i], equalTo(expected));
                            }
                        }
                    }
                    assertThat(input.getFilePointer(), equalTo((long) numVectors * pairs));
                }
            }
        }
    }

    /** The integer sum of a vector's table entries maps back to its dot product with the query to within the table rounding. */
    public void testTablesApproximateDotProduct() {
        int nDims = randomIntBetween(1, 1024);
        float center = ((1 << bitsPerDim) - 1) / 2f;
        float[] query = new float[nDims];
        byte[] levels = new byte[nDims];
        double exact = 0;
        for (int j = 0; j < nDims; j++) {
            query[j] = (float) random().nextGaussian();
            levels[j] = (byte) randomIntBetween(0, (1 << bitsPerDim) - 1);
            exact += query[j] * (levels[j] - center);
        }
        AshFastScan.Query fastScanQuery = AshFastScan.buildQuery(query, nDims, bitsPerDim);
        long raw = referenceSum(levels, 0, nDims, fastScanQuery.tables().bytes());
        // each entry is rounded by at most half a step of invScale
        int groups = 2 * AshFastScan.pairs(nDims, bitsPerDim);
        assertThat((double) fastScanQuery.dotProduct(raw), closeTo(exact, groups * 0.5 * fastScanQuery.invScale() + 1e-3));
    }

    private static ScoringQuery maxEntryTables(int pairs) {
        byte[] tables = new byte[pairs * AshFastScan.TABLE_BYTES_PER_PAIR];
        Arrays.fill(tables, (byte) AshFastScan.MAX_ENTRY);
        return new ScoringQuery(tables);
    }

    /** Sums the table entries of a vector's 4-bit groups, computed directly from its levels rather than a packed block. */
    private long referenceSum(byte[] levels, int offset, int nDims, byte[] tables) {
        int g = 4 / bitsPerDim;
        int groups = 2 * AshFastScan.pairs(nDims, bitsPerDim);
        long sum = 0;
        for (int m = 0; m < groups; m++) {
            int nibble = 0;
            for (int s = 0; s < g && m * g + s < nDims; s++) {
                nibble |= levels[offset + m * g + s] << (s * bitsPerDim);
            }
            sum += tables[m * 16 + nibble];
        }
        return sum;
    }

}
