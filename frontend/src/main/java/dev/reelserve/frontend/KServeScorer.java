package dev.reelserve.frontend;

import com.google.protobuf.ByteString;
import dev.reelserve.kserve.GRPCInferenceServiceGrpc;
import dev.reelserve.kserve.InferParameter;
import dev.reelserve.kserve.ModelInferRequest;
import dev.reelserve.kserve.ModelInferResponse;
import io.grpc.ManagedChannel;
import io.grpc.ManagedChannelBuilder;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * Remote inference over the Open Inference Protocol (KServe V2) gRPC API, raw FP32 tensors.
 * Co-located vs remote topology is just the address: localhost:8001 vs the engine container/host.
 */
public final class KServeScorer implements Scorer {
    private final ManagedChannel channel;
    private final GRPCInferenceServiceGrpc.GRPCInferenceServiceBlockingStub stub;
    private final int dim;
    private final long deadlineMs;
    private final String target;

    public KServeScorer(String target, int dim, long deadlineMs) {
        this.target = target; this.dim = dim; this.deadlineMs = deadlineMs;
        channel = ManagedChannelBuilder.forTarget(target).usePlaintext().maxInboundMessageSize(64 << 20).build();
        stub = GRPCInferenceServiceGrpc.newBlockingStub(channel);
    }

    @Override public String name() { return "remote (KServe V2 gRPC -> " + target + ")"; }

    private static ByteString fp32(float[] a, int off, int len) {
        ByteBuffer b = ByteBuffer.allocate(len * 4).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(a, off, len);
        return ByteString.copyFrom(b.array());
    }

    @Override
    public float[] score(float[] user, float[] cand, int n, Map<String, Double> extra) {
        int w = dim + 2;
        ModelInferRequest req = ModelInferRequest.newBuilder()
                .setModelName("ranker")
                .addInputs(ModelInferRequest.InferInputTensor.newBuilder().setName("user").setDatatype("FP32").addShape(1).addShape(dim))
                .addInputs(ModelInferRequest.InferInputTensor.newBuilder().setName("candidates").setDatatype("FP32").addShape(n).addShape(w))
                .addRawInputContents(fp32(user, 0, dim))
                .addRawInputContents(fp32(cand, 0, n * w))
                .build();
        ModelInferResponse resp = stub.withDeadlineAfter(deadlineMs, TimeUnit.MILLISECONDS).modelInfer(req);
        float[] out = new float[n];
        resp.getRawOutputContents(0).asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out);
        for (Map.Entry<String, InferParameter> e : resp.getParametersMap().entrySet()) extra.put(e.getKey(), e.getValue().getDoubleParam());
        return out;
    }

    @Override public void close() throws InterruptedException { channel.shutdownNow().awaitTermination(2, TimeUnit.SECONDS); }
}
