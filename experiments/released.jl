# Replay the public distribution calls at the notebook dimension. Historical
# error tensors are reserved for analysis. They never enter a fit.
using LinearAlgebra, SHA, Random
include(joinpath(@__DIR__, "author_design.jl"))
const DIR, RAW, ACTION=ARGS[1:3]
@assert Threads.nthreads()==1 && Base.ENDIAN_BOM == 0x04030201
BLAS.set_num_threads(1)

if ACTION=="data"
    mkpath(DIR)
    open(joinpath(DIR,"jobs.txt"),"w") do io
        for kind in ("grid","count")
            original_inputs(50,kind) do x,family,p,i,j,t,n1,n2,wrong,ix
                id=family*string(ix)
                seed=(family=="grid" ? 31200000 : 31300000)+ix
                path=joinpath(DIR,id*".bin")
                write(path,x)
                sha=bytes2hex(open(sha256,path))
                println(io,join((id,seed,sha,family,p,i,j,t,n1,n2,wrong)," "))
            end
            println("Created ",kind);flush(stdout)
        end
    end
    exit()
end
@assert ACTION=="fit"
for (name, sha) in (("cluster.jl","561a28c2ee689a1dcdba2c16a38fffe247ddd457164064c36be241d4bbdd62d4"),
                    ("alpcahus.jl","0006b800068b837c5bd1fafcef5769a7c7d7986de5ec9d4ef581461b596d8092"))
    path=joinpath(RAW,name)
    @assert bytes2hex(open(sha256,path)) == sha
    include(path)
end
function fit(job)
    id,seed,sha,kind,p,i,j,t,n1,n2,_=split(job)
    file=joinpath(DIR,id*".bin")
    @assert bytes2hex(open(sha256,file))==sha
    x=read!(file,Matrix{Float64}(undef,parse(Int,p),2*(parse(Int,n1)+parse(Int,n2))))
    Random.seed!(parse(Int,seed))
    z=ALPCAHUS(x,2,[3,3]; B=128,q=24,T=3,alpcahIter=20,
               subspaceMethod=:alpcah,finalStep=true,varfloor=1e-9)
    @assert all(c->c in (1,2),z)
    write(joinpath(DIR,id*".lab"),UInt8.(z).-UInt8(1))
end
offset, step = parse.(Int,ARGS[4:5])
lines=readlines(joinpath(DIR,"jobs.txt"))[1+offset:step:end]
for (n,line) in enumerate(lines)
    fit(line)
    if n%25==0 || n==length(lines)
        println("checked release ",offset," ",n,"/",length(lines));flush(stdout)
    end
end

