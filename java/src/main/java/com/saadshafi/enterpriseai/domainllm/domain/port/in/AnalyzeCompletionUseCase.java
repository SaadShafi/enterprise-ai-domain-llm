package com.saadshafi.enterpriseai.domainllm.domain.port.in;

import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionRequest;
import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionResult;

/** Inbound port (driving side): what the outside world can ask this service to do. */
public interface AnalyzeCompletionUseCase {

    CompletionResult analyze(CompletionRequest request);
}
