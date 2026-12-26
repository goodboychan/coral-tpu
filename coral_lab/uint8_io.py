#!/usr/bin/env python3
"""Give a fully int8 .tflite model uint8 inputs and outputs.

Adds a QUANTIZE operation at each int8 input and output. The scale stays the same and the
zero point moves by 128, so every value maps exactly and no precision is lost. Run this on
the uncompiled model, then compile the result for the Edge TPU. Needs ai-edge-litert.
"""
import argparse
import copy
from pathlib import Path

import flatbuffers
from ai_edge_litert import schema_py_generated as schema


def add_quantize(model, graph, index, is_input):
    """Return the index of a new uint8 tensor connected to an int8 one."""
    inner = graph.tensors[index]
    if inner.type != schema.TensorType.INT8 or len(inner.quantization.scale) != 1:
        raise SystemExit("Every input and output must be int8 with a single scale")
    outer = copy.deepcopy(inner)
    outer.type = schema.TensorType.UINT8
    outer.buffer = 0  # Buffer 0 is always empty: the value is supplied at run time.
    outer.quantization.zeroPoint = [int(inner.quantization.zeroPoint[0]) + 128]
    inner.name += b"_int8"
    graph.tensors.append(outer)
    new = len(graph.tensors) - 1

    operation = schema.OperatorT()
    operation.opcodeIndex = len(model.operatorCodes) - 1
    operation.inputs, operation.outputs = ([new], [index]) if is_input else ([index], [new])
    operation.builtinOptionsType = schema.BuiltinOptions.QuantizeOptions
    operation.builtinOptions = schema.QuantizeOptionsT()
    graph.operators.insert(0 if is_input else len(graph.operators), operation)
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.model.resolve():
        parser.error("Choose an output file distinct from the model")

    model = schema.ModelT.InitFromObj(schema.Model.GetRootAs(args.model.read_bytes(), 0))
    if len(model.subgraphs) != 1:
        raise SystemExit("Only models with one subgraph are supported")
    graph = model.subgraphs[0]
    code = schema.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = schema.BuiltinOperator.QUANTIZE
    code.version = 1
    model.operatorCodes.append(code)

    inputs = {int(index): add_quantize(model, graph, int(index), True) for index in graph.inputs}
    outputs = {int(index): add_quantize(model, graph, int(index), False) for index in graph.outputs}
    graph.inputs, graph.outputs = list(inputs.values()), list(outputs.values())
    moved = {**inputs, **outputs}
    for signature in model.signatureDefs or []:
        for entry in (*signature.inputs, *signature.outputs):
            entry.tensorIndex = moved[entry.tensorIndex]

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), b"TFL3")
    args.output.write_bytes(builder.Output())
    print("Wrote {} ({} operations)".format(args.output, len(graph.operators)))


if __name__ == "__main__":
    main()
