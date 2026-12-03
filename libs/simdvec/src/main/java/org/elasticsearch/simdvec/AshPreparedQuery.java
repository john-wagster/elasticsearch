/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the "Elastic License
 * 2.0", the "GNU Affero General Public License v3.0 only", and the "Server Side
 * Public License v 1"; you may not use this file except in compliance with, at
 * your election, the "Elastic License 2.0", the "GNU Affero General Public
 * License v3.0 only", or the "Server Side Public License, v 1".
 */

package org.elasticsearch.simdvec;

/**
 * A projected ASH query prepared for one of the layouts that need no per-document correction beyond scale and offset
 * ({@link AshFastScan}, {@link AshInt4Row}): what the scorer is handed, and how its integer result maps back to the
 * approximate dot product {@code <q, code - center>}.
 */
public interface AshPreparedQuery {

    /** The query as the scorer takes it. */
    ScoringQuery scoringQuery();

    /** Returns the approximate dot product with the code the scorer returned {@code raw} for. */
    float dotProduct(float raw);
}
