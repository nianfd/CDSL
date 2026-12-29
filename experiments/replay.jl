# Verification of the fixed row pools and training split in the released notebooks.
using Random, LinearAlgebra, SHA
const WORK, RAW, ACTION = ARGS[1:3]
@assert Threads.nthreads() == 1 && Base.ENDIAN_BOM == 0x04030201
BLAS.set_num_threads(1)
if ACTION == "indices"
    # StatsBase is pinned in the manifest as a transitive dependency of FlipPA.
    stats = Base.require(Base.PkgId(Base.UUID("2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"), "StatsBase"))
    # Build observations in the order in astronomy_spectra/main1.ipynb.
    bal = randperm(MersenneTwister(4321), 2705)[1:2500]
    low = randperm(MersenneTwister(4321), 5928)[1:2500]
    pine = stats.sample(Xoshiro(123), 1:10249, 10249, replace=false)
    open(joinpath(WORK, "source_indices.csv"), "w") do io
        println(io, "case,seed,index_a,index_b")
        for (name,n,reps,base) in (("spectrum400",400,50,2986000), ("spectrum200",200,100,2987000))
            for j in 0:reps-1
                rng=Xoshiro(base+j)
                left = bal[shuffle(rng,1:2500)[1:n]]
                right = low[shuffle(rng,1:2500)[1:n]]
                println(io, name, ",", base+j, ",", join(left," "), ",", join(right," "))
            end
        end
        println(io, "scene,123,", join(pine," "), ",")
    end
    exit()
end
@assert ACTION == "fit"
for (file, sha) in (("cluster.jl","561a28c2ee689a1dcdba2c16a38fffe247ddd457164064c36be241d4bbdd62d4"),
                    ("alpcahus.jl","0006b800068b837c5bd1fafcef5769a7c7d7986de5ec9d4ef581461b596d8092"))
    path = joinpath(RAW, file)
    @assert bytes2hex(open(sha256,path)) == sha
    include(path)
end

function replay(job)
    key, seed, rows, cols, sha = split(job)
    path = joinpath(WORK, key*".bin")
    @assert bytes2hex(open(sha256,path)) == sha
    n = parse(Int,cols)
    data = read!(path, Matrix{Float64}(undef, parse(Int,rows), n))
    Random.seed!(parse(Int,seed))
    if n==10249
        train=data[:,1:2500]
        labels=ALPCAHUS(train,16,fill(5,16); B=32,q=16,T=3,alpcahIter=5,
                        subspaceMethod=:alpcah, finalStep=false, spectralStart=false)
        bases=[fastALPCAH(train[:,labels.==j],5;alpcahIter=10) for j in 1:16]
        pred=clusterAssignment(data,bases,16)
    else
        @assert n in (400,800)
        # Article size and B=16 benchmark settings vs. executable scoring cell.
        b, inner = n==800 ? (16,5) : (64,10)
        pred=ALPCAHUS(data,2,[3,3];B=b,q=50,T=3,alpcahIter=inner,
                      subspaceMethod=:alpcah, finalStep=true, spectralStart=false)
    end
    @assert length(pred)==n
    write(joinpath(WORK,key*".pred"), Int32.(vec(pred)).-Int32(1))
    println("checked ",key); flush(stdout)
end
offset, step = parse.(Int,ARGS[4:5])
foreach(replay, readlines(joinpath(WORK,"manifest.txt"))[1+offset:step:end])

