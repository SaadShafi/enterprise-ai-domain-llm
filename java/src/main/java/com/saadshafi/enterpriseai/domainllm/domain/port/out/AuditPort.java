package com.saadshafi.enterpriseai.domainllm.domain.port.out;

import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionRequest;
import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionResult;

/** Outbound port for the audit trail (log, database or event store). */
@FunctionalInterface
public interface AuditPort {

    void record(CompletionRequest request, CompletionResult result);
}
