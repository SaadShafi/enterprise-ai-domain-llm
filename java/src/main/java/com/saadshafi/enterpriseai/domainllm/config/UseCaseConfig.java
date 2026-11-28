package com.saadshafi.enterpriseai.domainllm.config;

import com.saadshafi.enterpriseai.domainllm.application.CompletionService;
import com.saadshafi.enterpriseai.domainllm.domain.policy.RiskPolicy;
import com.saadshafi.enterpriseai.domainllm.domain.port.in.AnalyzeCompletionUseCase;
import com.saadshafi.enterpriseai.domainllm.domain.port.out.AuditPort;
import com.saadshafi.enterpriseai.domainllm.domain.port.out.ModelInferencePort;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/** Composition root: wires framework-free use cases to their adapters. */
@Configuration
public class UseCaseConfig {

    @Bean
    RiskPolicy riskPolicy(
            @Value("${risk.medium-threshold:0.5}") double medium,
            @Value("${risk.high-threshold:0.8}") double high) {
        return new RiskPolicy(medium, high);
    }

    @Bean
    AnalyzeCompletionUseCase analyzeCompletionUseCase(ModelInferencePort inference, AuditPort audit, RiskPolicy policy) {
        return new CompletionService(inference, audit, policy);
    }
}
