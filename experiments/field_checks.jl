# The Indian Pines notebook leaves EKSS q at the default (64), whereas
# ALPCAHUS uses q=16. Apply the notebook configuration to both input versions.
using Random, LinearAlgebra, SHA
const WORK, RAW = ARGS[1:2]
@assert Threads.nthreads()==1 && Base.ENDIAN_BOM==0x04030201
BLAS.set_num_threads(1)
for (file, sha) in (("cluster.jl","561a28c2ee689a1dcdba2c16a38fffe247ddd457164064c36be241d4bbdd62d4"),
                    ("alpcahus.jl","0006b800068b837c5bd1fafcef5769a7c7d7986de5ec9d4ef581461b596d8092"))
    path = joinpath(RAW, file)
    @assert bytes2hex(open(sha256,path)) == sha
    include(path)
end
function fit_one(line)
    key, seed, sha = split(line)
    f=joinpath(WORK,key*".bin")
    @assert bytes2hex(open(sha256,f))==sha
    y=read!(f, Matrix{Float64}(undef, 200, 10249))
    train=y[:,1:2500]
    Random.seed!(parse(Int,seed))
    labels=ALPCAHUS(train,16,fill(5,16);B=32,T=3,alpcahIter=5,
                    subspaceMethod=:pca, finalStep=false,spectralStart=false)
    bases=[fastPCA(train[:,labels.==j],5) for j=1:16]
    out=vec(Int32.(clusterAssignment(y,bases,16))).-Int32(1)
    @assert length(out)==10249 && all(0 .<= out .< 16)
    write(joinpath(WORK,key*".pred"),out)
    println("scored ",key);flush(stdout)
end
foreach(fit_one,readlines(joinpath(WORK,"pines.txt")))

