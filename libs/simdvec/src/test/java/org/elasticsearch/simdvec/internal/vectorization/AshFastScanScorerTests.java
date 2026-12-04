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
import org.elasticsearch.simdvec.AshFastScan;
import org.elasticsearch.simdvec.AshFastScanTests;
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
 * Tests that the scalar and native {@link AshFastScanScorer}s give, for blocks packed by {@link AshFastScan}, full and tail
 * ones, exactly the sum of table entries a scalar reference computes from the unpacked levels.
 */
public class AshFastScanScorerTests extends BaseVectorizationTests {

    /** How many pairs of groups the native kernels add up in 16-bit lanes before widening the sums. */
    private static final int KERNEL_FLUSH_PAIRS = 256;

    private final DirectoryType directoryType;

    public AshFastScanScorerTests(DirectoryType directoryType) {
        this.directoryType = directoryType;
    }

    @ParametersFactory
    public static Iterable<Object[]> parametersFactory() {
        return () -> Arrays.stream(DirectoryType.values()).map(d -> new Object[] { d }).iterator();
    }

    /**
     * Writes a posting list of full blocks and a tail block, with random dimensions that often leave the last group or pair
     * partly padded, and checks the scalar and native scorers against the reference, in bulk and masked, and that each
     * consumes exactly the bytes of the blocks. The native kernels sum table entries in 16 bits and widen the sums every
     * {@link #KERNEL_FLUSH_PAIRS} pairs, so some vectors span several flushes, some with every entry at its maximum.
     */
    public void testScoresMatchReference() throws IOException {
        int bitsPerDim = randomFrom(1, 2);
        int nDims = randomBoolean()
            ? randomIntBetween(1, 600)
            : randomIntBetween((KERNEL_FLUSH_PAIRS + 1) * 8 / bitsPerDim, (2 * KERNEL_FLUSH_PAIRS + 20) * 8 / bitsPerDim);
        int numVectors = AshFastScan.BLOCK_SIZE * randomIntBetween(0, 3) + randomIntBetween(1, AshFastScan.BLOCK_SIZE);
        int pairs = AshFastScan.pairs(nDims, bitsPerDim);
        byte[] levels = AshFastScanTests.randomLevels(numVectors * nDims, bitsPerDim);
        AshFastScan.Query fastScanQuery = AshFastScan.buildQuery(randomFloatVector(nDims), nDims, bitsPerDim);
        assertThat(fastScanQuery.tables().bytes().length, equalTo(pairs * AshFastScan.TABLE_BYTES_PER_PAIR));
        // tables of only the largest entries give the largest sums the 16-bit lanes ever hold
        ScoringQuery scoringQuery = randomBoolean() ? fastScanQuery.tables() : maxEntryTables(pairs);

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
                IndexInput nativeInput = in.clone();
                AshScorer<ScoringQuery> nativeScorer = nativeProvider().getVectorScorerFactory()
                    .newAshFastScanScorer(nativeInput, nDims, bitsPerDim);
                if (NativeAshFastScanScorer.supports(nativeInput)) {
                    assertThat(nativeScorer, instanceOf(NativeAshFastScanScorer.class));
                }
                assertScoresMatchReference(nativeScorer, nativeInput, scoringQuery, levels, nDims, bitsPerDim, numVectors);
                IndexInput scalarInput = in.clone();
                AshScorer<ScoringQuery> scalarScorer = new AshFastScanScorer(scalarInput, nDims, bitsPerDim);
                assertScoresMatchReference(scalarScorer, scalarInput, scoringQuery, levels, nDims, bitsPerDim, numVectors);
            }
        }
    }

    private static void assertScoresMatchReference(
        AshScorer<ScoringQuery> scorer,
        IndexInput input,
        ScoringQuery scoringQuery,
        byte[] levels,
        int nDims,
        int bitsPerDim,
        int numVectors
    ) throws IOException {
        String name = scorer.getClass().getSimpleName();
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
                    long expected = AshFastScanTests.referenceSum(levels, (start + i) * nDims, nDims, bitsPerDim, scoringQuery.bytes());
                    assertThat(name + " vector " + (start + i), (long) scores[i], equalTo(expected));
                }
            }
        }
        assertThat(name, input.getFilePointer(), equalTo((long) numVectors * AshFastScan.pairs(nDims, bitsPerDim)));
    }

    private static ScoringQuery maxEntryTables(int pairs) {
        byte[] tables = new byte[pairs * AshFastScan.TABLE_BYTES_PER_PAIR];
        Arrays.fill(tables, (byte) AshFastScan.MAX_ENTRY);
        return new ScoringQuery(tables);
    }
}
