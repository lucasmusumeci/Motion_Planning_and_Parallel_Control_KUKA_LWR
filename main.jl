using Optim, LinearAlgebra
using JuMP, Ipopt
using Plots
using Statistics

#connexion avec VREP
PATHCSIM="/home/lucas/Documents/Polytech/S9/CmdAvancee/TP2/CoppeliaSim/";
include("/home/lucas/Documents/Polytech/S9/CmdAvancee/TP2/CoppeliaSim/lib-robotique.jl");
include("/home/lucas/Documents/Polytech/S9/CmdAvancee/TP2/CoppeliaSim/lib-CSim.jl");

global clientID=startsimulation(simx_opmode_oneshot) # On lance une instance de connexion avec VREP

if clientID==0
    println("Connection established")
else
    println("Connection error")
end

T7=zeros(4, 4);
init_pos()

global rob=CreateRobotKukaLwr();
# Initial joint configuration, giving Pos_init = [-0.3668, -0.0379, 0.8634]
θinit = [0.143019, -0.109465, -0.011994, -1.1788, -0.154233, 0.93555, 0.264868];
Posinit = [-0.3668, -0.0379, 0.8634];

# Desired end-effector position
#global Pref = [0.0, -0.0379, 0.5];
#global Pref = [2.0, 0.0, 2.0];          # example to test unreachable position
global Pref = [0.15, -0.0379, 0.5];     # straight line example
#global Pref = [0.6, -0.0379, 0.3];      # example to test horizontal path generation
#global Pref = [-0.3668, -0.0379, 0.1];  # example to test vertical path generation


# Joint limits
#θmin = [-1.2, -1.2, -1.2, -1.2, -1.2, -1.2, -1.2];
#θmax = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

θmin = [-170, -120, -170, -120, -170, -120, -170] *pi/180;
θmax = [170, 120, 170, 120, 170, 120, 170] *pi/180;

# Obstacles are represented as (x center, z center, radius) tuples.
global obstacles = [(-0.15, 0.5, 0.15), (0.0, 0.0, 0.2)];  # straight line example
#global obstacles = [(0.30, 0.30, 0.20), (-0.20, 0.20, 0.25), (-0.60, 0.20, 0.25), (0.0, 0.8, 0.25), (0.0, 1.2, 0.25)]; # example to test horizontal path generation
#global obstacles = [(-0.45, 0.65, 0.1), (0.0, 0.45, 0.3), (-0.8, 0.45, 0.3), (-0.35, 0.25, 0.1)]; # example to test vertical path generation

# Position of the end effector for a joint vector x
function Pos(x)
    T = MGD(x, rob)
    return T[1:3, 4]
end

# Cost: squared norm of the position error
function f(x, target=Pref)
    e = target - Pos(x)
    return dot(e, e)
end

function MGI(target, θstart; tolerance=1e-3)
    result = optimize(q -> f(q, target), θstart, LBFGS())
    θ = clamp.(Optim.minimizer(result), θmin, θmax)
    position_error = norm(target - Pos(θ))
    position_error <= tolerance ||
        println("MGI failed to reach target; position error = $position_error")
    return θ
end

function inverseKinematicsPos(θi, Pf, rob, dP, dt)
    q = θi
    q_collect = Vector{Vector{Float64}}()
    push!(q_collect, copy(q))
    t0 = time()
    # First time to get inside the while
    Te = MGD(q, rob)
    Pe = Te[1:3, 4]
    ϵP = Pf .- Pe
    i=0
    Kp = 1.0
    while norm(ϵP) > 1e-4 && i < 1000
        ϵP = Pf .- Pe
        dPe = Kp*ϵP .+ dP
        J = Jacobian(q, rob, Pe)[1:3, :]
        dq = LinearAlgebra.pinv(J) * dPe

        q = q + dq*dt
        push!(q_collect, copy(q))
        setjointposition(clientID, q, 7, simx_opmode_oneshot, objectname_kuka)
        t1 = time()
        sleep(max(0.0, round(dt-(t1-t0), digits=4)))

        # Recalcul de Pe avec MGDrob
        t0 = time()
        Te = MGD(q, rob)
        Pe = Te[1:3, 4]
        i=i+1
    end

    return q_collect
end

#= Le probleme de cette methode est qu'elle ne fonctionne que si on se déplace principalement selon l'axe Ox
De plus, j'ai l'impresion que le solveur établi de lui même des conditions initiales (principalement la direction de départ du chemin) qui ne sont pas forcément les meilleures.
Le soucis est qu'il ne va plus modifier ces valeurs initiales une fois établies.
On constate ça par le fait qu'il ne va pas forcement trouver le chemin tout droit s'il n'y a pas d'obstacles entre les deux points
=#
# function path_generator(pa, pb, obstacles)   # obstacles = [(xc, zc, R), ...]
#     xa, za = pa[1], pa[3]
#     xb, zb = pb[1], pb[3]
#     model = Model(Ipopt.Optimizer)
#     @variable(model, c[1:6])
#     xs = range(xa, xb, length=100)
#     z(x) = sum(c[k]*x^(k-1) for k in 1:6)
#     cost = sum((c[k])^2 for k in 3:6)

#     @objective(model, Min, cost)

#     @constraint(model, z(xa) == za)
#     @constraint(model, z(xb) == zb)
#     for (xc, zc, R) in obstacles, x in xs
#         @constraint(model, (x-xc)^2 + (z(x)-zc)^2 >= R^2)        
#     end

#     optimize!(model)
#     has_values(model) || error("Path optimization failed: $(termination_status(model))")
#     return [(x, sum(value(c[k])*x^(k-1) for k in 1:6)) for x in xs]
# end


#= Generation de chemin (polynome de degre 5) evitant des obstacles circulaires. C'est le code de Claude mais l'idée est de moi :)
 
 1. Changement de repere : origine en A, axe Ox local dirige de A vers B,
    Dans ce repere : A = (0,0), B = (L,0).
 2. Multi-start Ipopt : 3 pentes initiales en A, correspondant aux directions
    dir(B)-60, 0, +60 degres (dir(B) = 0 dans le repere local).
 3. On garde la solution faisable de cout minimal.
 4. Retour dans le repere global : liste de (x, z), comme avant (compatible plot_path).
=#
function path_generator(pa, pb, obstacles; n_samples=100, verbose=false)
    # ---------- Changement de repere ----------
    A = [pa[1], pa[3]]
    B = [pb[1], pb[3]]
    AB = B - A
    L = norm(AB)
    L > 1e-9 || error("path_generator: A and B coincide")

    ex = AB / L                  # axe Ox local (A -> B)
    ez = [-ex[2], ex[1]]         # axe Oz local (rotation +90 deg)

    to_local(p) = [dot(p - A, ex), dot(p - A, ez)]
    to_global(q) = A + q[1]*ex + q[2]*ez

    # Obstacles exprimes dans le repere local : (x_loc, z_loc, R)
    obs_loc = [(to_local([xc, zc])..., R) for (xc, zc, R) in obstacles]

    xs = range(0.0, L, length=n_samples)

    # ---------- Multi-start ----------
    angles_deg = [-60.0, 0.0, 60.0]

    best_c = nothing
    best_cost = Inf
    best_ang = NaN

    for ang in angles_deg
        s = tan(deg2rad(ang))
        # Estimation initiale : z0(x) = s*x*(1 - x/L)
        # (passe par A et B, pente s en A)
        c0 = [0.0, s, -s/L, 0.0, 0.0, 0.0]

        model = Model(Ipopt.Optimizer)
        set_silent(model)
        @variable(model, c[1:6])
        set_start_value.(c, c0)

        z(x) = sum(c[k]*x^(k-1) for k in 1:6)

        @objective(model, Min, sum(c[k]^2 for k in 3:6))

        @constraint(model, z(0.0) == 0.0)
        @constraint(model, z(L) == 0.0)
        for (xc, zc, R) in obs_loc, x in xs
            @constraint(model, (x - xc)^2 + (z(x) - zc)^2 >= R^2)
        end

        println("optimize! time :")
        @time optimize!(model)

        status = termination_status(model)
        ok = has_values(model) &&
            status in (MOI.LOCALLY_SOLVED, MOI.ALMOST_LOCALLY_SOLVED)

        if ok
            cost = objective_value(model)
            verbose && println("  start ", ang, " deg: cost = ", cost, " (", status, ")")
            if cost < best_cost
                best_cost = cost
                best_c = value.(c)
                best_ang = ang
            end
        else
            verbose && println("  start ", ang, " deg : failed (", status, ")")
        end
    end

    best_c === nothing && error("path_generator: none of the 3 optimizations converged")
    println("Best angle = ", best_ang, " deg, optimal cost = ", best_cost)

    # ---------- Retour dans le repere global ----------
    path = Tuple{Float64,Float64}[]
    for x in xs
        zl = sum(best_c[k]*x^(k-1) for k in 1:6)
        g = to_global([x, zl])
        push!(path, (g[1], g[2]))
    end
    return path
end

function plot_path(path, pa, pb, obstacles)
    xs = [p[1] for p in path]
    zs = [p[2] for p in path]

    plt = plot(xs, zs, label="Trajectory", color=:blue, lw=2, xlabel="x(m)", ylabel="z(m)", aspect_ratio=:equal)

    scatter!([pa[1], pb[1]], [pa[3], pb[3]], label="Start/end points", color=:red, markerstrokecolor=:black)

    for (i, (xc, zc, radius)) in enumerate(obstacles)
        scatter!([xc], [zc], label=(i == 1 ? "Circle center" : nothing), color=:green, markerstrokecolor=:black, markersize=5)

        theta = range(0, 2pi, length=100)
        ox = xc .+ radius * cos.(theta)
        oz = zc .+ radius * sin.(theta)

        colors = (:orange, :blue, :green, :purple, :red)
        color = colors[mod1(i, length(colors))]
        plot!(ox, oz, label="Obstacle $i", color=color, ls=:dash, lw=1.5)
    end

    display(plt)
end

# Report the first sample separately as warm-up; steady-state statistics exclude it.
function print_stat(label, v)
    length(v) > 1 || error("Not enough measurements after warm-up for $label")
    steady = v[2:end]
    stddev = length(steady) > 1 ? round(1e3*std(steady), digits=3) : "n/a"
    println(label, " warm-up (excluded): ", round(1e3*first(v), digits=3), " ms")
    println(label, " steady state (n=", length(steady), "): avg=", round(1e3*mean(steady), digits=3),
            " stddev=", stddev, " min=", round(1e3*minimum(steady), digits=3),
            " max=", round(1e3*maximum(steady), digits=3), " ms")
end

function execute_path(path, θstart, pa, pb, dt; tolerance=1e-3)
    isapprox(pa[2], pb[2]; atol=1e-6) ||
        error("The x-z path assumes a constant y coordinate")

    θ = copy(θstart)
    joint_path = Vector{Vector{Float64}}()
    t_mgi = Float64[]
    t_setjointposition = Float64[]
    err_max = 0.0
    for (x, z) in path
        target = [x, pa[2], z]
        t0 = time()
        θ = MGI(target, θ; tolerance=tolerance)
        push!(t_mgi, time() - t0)
        err_max = max(err_max, norm(target - Pos(θ)))
        push!(joint_path, copy(θ))
    end

    for q in joint_path
        t0 = time()
        setjointposition(clientID, q, 7, simx_opmode_oneshot, objectname_kuka)
        push!(t_setjointposition, time() - t0)
        sleep(dt)
    end

    println("Maximum MGI error along the path = ", err_max, " m")
    print_stat("MGI", t_mgi)
    print_stat("setjointposition", t_setjointposition)
    return joint_path
end

println("Pos(θinit) = ", Pos(θinit))
println("Initial joint conditions θinit = ", θinit)

#@time results = optimize(f, θinit, LBFGS())   # Sans contraintes
# @time results = optimize(f, θmin, θmax, θinit, IPNewton())     # Avec contraintes
# θ = Optim.minimizer(results)

# println(results)
# println("θ final = ", θ)
# println("Pos(θ)  = ", Pos(θ))
# println("Final error = ", norm(Pref - Pos(θ)))

# ---------- CoppeliaSim display ----------

setjointposition(clientID, θinit, 7, simx_opmode_oneshot, objectname_kuka)
sleep(2)

# inverseKinematicsPos(θinit, Pref, rob, [0.0, 0.0, 0.0], 0.050)

# setjointposition(clientID, θ, 7, simx_opmode_oneshot, objectname_kuka)
# sleep(2)

println("path_generator time :")
path = @time path_generator(Posinit, Pref, obstacles, n_samples=50)

# Distance minimale (bord des cercles) entre les points du chemin et les obstacles
dmin = minimum(hypot(x - xc, z - zc) - R for (x, z) in path, (xc, zc, R) in obstacles)
println("Minimum distance to obstacles = ", dmin, " m")

plot_path(path, Posinit, Pref, obstacles)
joint_path = execute_path(path, θinit, Posinit, Pref, 0.05; tolerance=1e-3)

println("Final error = ", norm(Pref - MGD(joint_path[end], rob)[1:3, 4]));

stopsimulation(clientID, simx_opmode_oneshot)
println("Stopped.")