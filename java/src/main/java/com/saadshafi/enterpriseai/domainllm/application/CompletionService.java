package com.saadshafi.enterpriseai.domainllm.application;

import com.saadshafi.enterpriseai.domainllm.domain.model.Prediction;
import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionRequest;
import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionResult;
import com.saadshafi.enterpriseai.domainllm.domain.policy.RiskPolicy;
import com.saadshafi.enterpriseai.domainllm.domain.port.in.AnalyzeCompletionUseCase;
import com.saadshafi.enterpriseai.domainllm.domain.port.out.AuditPort;
import com.saadshafi.enterpriseai.domainllm.domain.port.out.ModelInferencePort;
import java.util.Objects;

/**
 * Application service (use case). Framework-free: it only knows ports, which keeps it
 * testable without Spring and lets adapters be swapped (Adapter + Strategy patterns).
 */
public final class CompletionService implements AnalyzeCompletionUseCase {

    private final ModelInferencePort inference;
    private final AuditPort audit;
    private final RiskPolicy policy;

    public CompletionService(ModelInferencePort inference, AuditPort audit, RiskPolicy policy) {
        this.inference = Objects.requireNonNull(inference);
        this.audit = Objects.requireNonNull(audit);
        this.policy = Objects.requireNonNull(policy);
    }

    @Override
    public CompletionResult analyze(CompletionRequest request) {
        Prediction prediction = inference.predict(request);
        CompletionResult result = new CompletionResult(
                request.subjectId(),
                prediction.score(),
                policy.classify(prediction.score()),
                prediction.reasons(),
                prediction.modelVersion());
        audit.record(request, result);
        return result;
    }
}
