"""Pocket's flow step made quicker, same output bit for bit: python fast_pocket.py IN OUT

Every layer worked out the same shapes and position tables again: equal shapes are
asked for once, fixed ones are constants, and equal nodes are merged. The word table
(one scale a row) was unpacked whole on every step, words or not: now only the rows
looked up are.
"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference as SI


def merge_shapes(path):
    m=onnx.load(path); g=m.graph
    r=SI.infer_shapes(m,auto_merge=True,guess_output_rank=True)
    vi={v.name:[d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(r.graph.value_info)+list(r.graph.input)}
    # 1. one Shape per symbolic shape (the first in graph order), static ones constant, their picked dims constant
    first={}; ren={}; new=[]; shapes={}
    cons={i.name:nh.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type=="Constant": cons[n.output[0]]=nh.to_array(n.attribute[0].t) if n.attribute[0].name=="value" else None
    k=0
    def const(a):
        nonlocal k; k+=1; nm="fast_c%d"%k; g.initializer.append(nh.from_array(np.asarray(a),nm)); return nm
    dimsrc={}
    for n in g.node:
        n.input[:]=[ren.get(i,i) for i in n.input]
        if n.op_type=="Shape" and n.input[0] in vi and not n.attribute:
            d=vi[n.input[0]]; key=tuple(map(str,d))
            if all(isinstance(x,int) for x in d): ren[n.output[0]]=const(np.array(d,np.int64)); continue
            if key in first: ren[n.output[0]]=first[key]; continue
            first[key]=n.output[0]; shapes[n.output[0]]=d
        elif n.op_type=="Gather" and n.input[0] in shapes and cons.get(n.input[1]) is not None and cons[n.input[1]].size==1:
            ix=cons[n.input[1]]; d=shapes[n.input[0]][int(ix.ravel()[0])]
            if isinstance(d,int): ren[n.output[0]]=const(np.full(ix.shape,d,np.int64)); continue
            key=(d,ix.shape)
            if key in dimsrc: ren[n.output[0]]=dimsrc[key]; continue
            dimsrc[key]=n.output[0]
        new.append(n)
    # 2. merge equal nodes, to a fixed point in one pass (graph order)
    seen={}; ren2={}; keep=[]; cval={}
    outs={o.name for o in g.output}
    for i in list(g.initializer):
        a=nh.to_array(i)
        if a.size<=64:
            key=(a.dtype.str,a.shape,a.tobytes())
            if key in cval: ren2[i.name]=cval[key]
            else: cval[key]=i.name
    for n in new:
        n.input[:]=[ren2.get(i,i) for i in n.input]
        if n.op_type=="Constant" and n.attribute[0].name=="value":
            a=nh.to_array(n.attribute[0].t); key=(a.dtype.str,a.shape,a.tobytes()); 
            if key in cval: ren2[n.output[0]]=cval[key]; continue
            cval[key]=n.output[0]
        elif not n.op_type.startswith("Random"):
            key=(n.op_type,n.domain,tuple(n.input),len(n.output),tuple(sorted(a.SerializeToString() for a in n.attribute)))
            if key in seen and not outs&set(n.output):
                for a,b in zip(n.output,seen[key]): ren2[a]=b
                continue
            seen.setdefault(key,list(n.output))
        keep.append(n)
    # 3. dead nodes and constants
    used=set(outs); live=[]
    for n in reversed(keep):
        if set(n.output)&used: live.append(n); used|=set(n.input)
    a0=len(g.node); del g.node[:]; g.node.extend(reversed(live))
    ini=[i for i in g.initializer if i.name in used]; del g.initializer[:]; g.initializer.extend(ini); del g.value_info[:]
    print(a0,"->",len(g.node),"nodes"); return m


def lookup_packed(m):
    g=m.graph; I={i.name:nh.to_array(i) for i in g.initializer}; by={o:n for n in g.node for o in n.output}
    uses=collections.Counter(i for n in g.node for i in n.input); res=[]; drop=set(); mk=helper.make_node
    for n in g.node:
        d=by.get(n.input[0]) if n.op_type=="Gather" else None
        if d is None or d.op_type!="DequantizeLinear" or uses[d.output[0]]!=1 or d.input[0] not in I: res.append(n); continue
        q,sc=I[d.input[0]],I[d.input[1]]; ax=next((a.i for a in d.attribute if a.name=="axis"),1)
        assert ax==0 and sc.size==q.shape[0] and not any(a.i for a in n.attribute)
        assert len(d.input)<3 or not I[d.input[2]].any(), "zero points"
        o,ix=n.output[0],n.input[1]; drop.add(d.output[0]); g.initializer.append(nh.from_array(sc.reshape((-1,)+(1,)*(q.ndim-1)),o+"_scale"))
        res+=[mk("Gather",[d.input[0],ix],[o+"_q"],axis=0),mk("Cast",[o+"_q"],[o+"_f"],to=1),mk("Gather",[o+"_scale",ix],[o+"_s"],axis=0),mk("Mul",[o+"_f",o+"_s"],[o])]
    assert drop; res=[n for n in res if n.output[0] not in drop]
    used={i for n in res for i in n.input}; ini=[i for i in g.initializer if i.name in used]
    del g.initializer[:]; g.initializer.extend(ini); del g.node[:]; g.node.extend(res)


if __name__ == "__main__":
    m = merge_shapes(sys.argv[1])
    lookup_packed(m)
    onnx.checker.check_model(m)
    onnx.save(m, sys.argv[2])
