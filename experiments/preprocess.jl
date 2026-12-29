# All ALPCAHUS fits on the preprocessing controls use the public entry point.
# Each file stores training inputs only, except for Indian Pines where the last
# 7749 rows enter the final allocation, never the graph or the refit.
using LinearAlgebra, Random, SHA
const WORK, RAW = ARGS[1:2]
const WORKER, COUNT = parse.(Int, ARGS[3:4])
@assert Threads.nthreads()==1 && Base.ENDIAN_BOM==0x04030201
BLAS.set_num_threads(1)
for (file, sha) in (("cluster.jl","561a28c2ee689a1dcdba2c16a38fffe247ddd457164064c36be241d4bbdd62d4"),
                    ("alpcahus.jl","0006b800068b837c5bd1fafcef5769a7c7d7986de5ec9d4ef581461b596d8092"))
    path=joinpath(RAW,file)
    @assert bytes2hex(open(sha256,path))==sha
    include(path)
end

function fit(y, task, seed, q)
    Random.seed!(seed)
    if task=="grid"
        return ALPCAHUS(y,2,[3,3];B=128,q=q,T=3,alpcahIter=20,
                        subspaceMethod=:alpcah,finalStep=true,varfloor=1e-9)
    elseif task=="qso"
        @assert size(y)==(181,800) && q==50
        return ALPCAHUS(y,2,[3,3];B=64,q=50,T=3,alpcahIter=10,
                        subspaceMethod=:alpcah,finalStep=true)
    end
    @assert task=="pines" && size(y)==(200,10249) && q==16
    train=y[:,1:2500]
    lab=ALPCAHUS(train,16,fill(5,16);B=32,q=16,T=3,alpcahIter=5,
                 subspaceMethod=:alpcah,finalStep=false,spectralStart=false)
    bases=[fastALPCAH(train[:,lab.==j],5;alpcahIter=10) for j=1:16]
    return clusterAssignment(y,bases,16)
end

function run_one(line)
    key,task,src,p,n,seed,q,sha=split(line)
    bin=joinpath(WORK,key*"_"*src*".bin")
    suffix = task=="pines" ? ".hex" : ".lab"
    path=joinpath(WORK,key*"_"*src*"_"*q*suffix)
    if isfile(path)
        @assert first(split(read(path,String)))==sha
        return
    end
    @assert bytes2hex(open(sha256,bin))==sha
    x=read!(bin,Matrix{Float64}(undef,parse(Int,p),parse(Int,n)))
    tm=@elapsed labels=fit(x,task,parse(Int,seed),parse(Int,q))
    z=vec(Int.(labels)).-1
    k=task=="pines" ? 16 : 2
    @assert length(z)==size(x,2) && all(0 .<= z .< k)
    open(path*".partial","w") do io
        println(io,sha," ",tm," ",join(string.(z;base=16)))
    end
    mv(path*".partial",path)
end

function main()
    jobs=readlines(joinpath(WORK,"inputs.txt"))
    if length(ARGS)==5
        @assert ARGS[5] in ("grid","qso","pines")
        filter!(l->split(l)[2]==ARGS[5],jobs)
    end
    shuffle!(Xoshiro(29916000),jobs)
    ids=WORKER+1:COUNT:length(jobs)
    fit(randn(Xoshiro(992),100,24),"grid",993,24)
    for (i,index) in enumerate(ids)
        run_one(jobs[index])
        if i%50==0 || i==1 || i==length(ids)
            println("worker ",WORKER," ",i,"/",length(ids))
            flush(stdout)
        end
    end
end
main()
