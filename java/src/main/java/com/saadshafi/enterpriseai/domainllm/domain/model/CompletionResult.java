package com.saadshafi.enterpriseai.domainllm.domain.model;

import java.util.List;

/** Outcome returned to callers and written to the audit trail. */
public record CompletionResult(
        String subjectId,
        double score,
        RiskLevel riskLevel,
        List<String> reasons,
        String modelVersion) {

    public CompletionResult {
        reasons = reasons == null ? List.of() : List.copyOf(reasons);
    }
}
