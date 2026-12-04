/*
 * Copyright (c) 2026 Beestream Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package ai.beestream.jitnn.djl;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractSymbolBlock;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;

import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.onnx.OnnxSession;

/**
 * An ONNX model loaded by jitnn-onnx, as a DJL block. Inputs are matched to the graph's inputs by
 * name when the arrays are named after them, else by position; integer arrays (token ids) go in
 * as INT32. The outputs come back in the graph's order.
 */
public final class JitnnSymbolBlock extends AbstractSymbolBlock {

    private final JitnnNDManager manager;
    private OnnxSession session;

    JitnnSymbolBlock(JitnnNDManager manager) {
        this.manager = manager;
    }

    JitnnSymbolBlock(JitnnNDManager manager, OnnxSession session) {
        this.manager = manager;
        this.session = session;
        this.inputNames = session.inputNames();
    }

    /** The jitnn-onnx session behind this block. */
    public OnnxSession session() {
        return session;
    }

    @Override
    protected NDList forwardInternal(ParameterStore parameterStore, NDList inputs, boolean training, PairList<String, Object> params) {
        if (session == null) {
            throw new IllegalStateException("no model loaded into this block");
        }
        List<String> names = session.inputNames();
        if (inputs.size() != names.size()) {
            throw new IllegalArgumentException("the model takes " + names.size() + " inputs " + names + ", got " + inputs.size());
        }
        boolean byName = inputs.stream().allMatch(a -> a.getName() != null && names.contains(a.getName()));
        // outputs belong to the inputs' manager (the predictor's per-call manager), as in DJL's engines: on the
        // block's own manager (the model's) they, and every array derived from them, stayed open until the model closed
        JitnnNDManager calls = !inputs.isEmpty() && inputs.head().getManager() instanceof JitnnNDManager m ? m : manager;
        Map<String, Tensor> feed = new HashMap<>();
        List<JitnnNDArray> fed = new java.util.ArrayList<>();
        for (int i = 0; i < inputs.size(); i++) {
            NDArray a = inputs.get(i);
            JitnnNDArray j = calls.from(a);
            fed.add(j);
            Tensor t = a.getDataType().isInteger() ? JitnnNDArray.ints(j.tensor()) : j.tensor();
            feed.put(byName ? a.getName() : names.get(i), t);
        }
        Map<String, Tensor> out = session.run(feed);
        NDList result = new NDList();
        for (String name : session.outputNames()) {
            Tensor t = out.get(name);
            JitnnNDArray r = t.dtype() == DType.I32 ? calls.wrap(t.to(DType.F32), DataType.INT64) : calls.wrap(t, DataType.FLOAT32);
            // an output can be an input's storage (ONNX Identity, a reshape of an input): it keeps that input's
            // upload open, or closing the input first would release the storage the output still reads
            for (JitnnNDArray j : fed) {
                r.join(j.upload());
            }
            r.setName(name);
            result.add(r);
        }
        return result;
    }

    @Override
    public ai.djl.nn.ParameterList getDirectParameters() {
        return new ai.djl.nn.ParameterList();
    }

    @Override
    public PairList<String, Shape> describeInput() {
        PairList<String, Shape> d = new PairList<>();
        if (session != null) {
            for (String n : session.inputNames()) {
                d.add(n, null);
            }
        }
        return d;
    }
}
