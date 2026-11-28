package com.saadshafi.enterpriseai.domainllm.domain.port.out;

import com.saadshafi.enterpriseai.domainllm.domain.model.Prediction;
import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionRequest;

/** Outbound port (driven side): any model runtime (Python service, ONNX, DJL) can implement it. */
@FunctionalInterface
public interface ModelInferencePort {

    Prediction predict(CompletionRequest request);
}
