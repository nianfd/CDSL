# Input audit for the two public ALPCAHUS synthetic arrays.
# The four explicit seed streams, order of traversal and restarted Xoshiro
# draws follow the two released notebooks and helperFunctions.jl. No fitting
# parameters are selected here. The only comparison is to the saved PCA oracle.
using Random, LinearAlgebra, SHA
BLAS.set_num_threads(1)

function original_group(p, n1, n2, ratio, basis_seed, sample_seed)
    U = svd(randn(Xoshiro(basis_seed),p,3)).U
    # Uniform(-10,10) and Normal(0,sigma) with the same array calls.
    coeff = 20 .* rand(Xoshiro(sample_seed),3,n1+n2) .- 10
    signal = U*coeff
    e1 = sqrt(0.1) .* randn(Xoshiro(sample_seed),p,n1)
    e2 = sqrt(0.1*ratio) .* randn(Xoshiro(sample_seed),p,n2)
    return signal+hcat(e1,e2)
end

function original_inputs(f,p,kind)
    grid = kind=="grid"
    @assert grid || kind=="count"
    reps = grid ? 50 : 25
    cols = grid ? 5 : 6
    stream = [rand(Xoshiro(j),1:100000,reps*cols*5) for j in (1234,4321,2143,3412)]
    ix = 0
    for (i,ratio) in enumerate(range(1,300,5)), j in 1:cols, t in 1:reps
        ix += 1
        n1 = grid ? 6 : (5 << (j-1))
        n2 = grid ? round(Int,6*range(1,50,5)[j]) : 500
        a = original_group(p,n1,n2,ratio,stream[1][ix],stream[3][ix])
        b = original_group(p,n1,n2,ratio,stream[2][ix],stream[4][ix])
        y = hcat(a,b)
        u = svd(a[:,1:n1]).U[:,1:3]
        v = svd(b[:,1:n1]).U[:,1:3]
        labels = norm.(eachcol(u'*y)) .< norm.(eachcol(v'*y))
        n = n1+n2
        err = sum(labels[1:n])+n-sum(labels[n+1:end])
        wrong = min(err,2*n-err)
        f(y,kind,p,i,j,t,n1,n2,wrong,ix)
    end
end

function check_design(dir)
    mkpath(dir)
    open(joinpath(dir,"design_match.csv"),"w") do io
        println(io,"case,dimension,i,j,t,n1,n2,oracle_wrong")
        for type in ("grid","count"),p in (50,100)
            original_inputs(p,type) do y,kind,dim,i,j,t,n1,n2,wrong,ix
                println(io,join((kind,dim,i,j,t,n1,n2,wrong),","))
            end
            println("Oracle audit ",type," p=",p)
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    check_design(ARGS[1])
end

