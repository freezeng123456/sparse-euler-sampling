# A query lower bound for the exact isotropic diffusion skeleton

Fix \(d\ge3\), \(s>0\) and \(0\le\varepsilon<1\). Let \(X_0=0\) and
\[
  dX_t=\sigma(X_t)\,dB_t
\]
in the Itô sense, with \(B\) standard \(d\)-dimensional Brownian motion and scalar \(\sigma\). The oracle gives exact point values of \(\sigma\) at adaptively chosen points. Charge all calls including preprocessing, and allow independent randomness and free computation. Require the joint law of the output at dates \(i/N\), \(1\le i\le N\), to be within TV distance \(\varepsilon\) of the true joint law for every input. Then
\[
 \sup_\sigma E_\sigma[\#\mathrm{calls}]
 \gtrsim_{d,s,\varepsilon,\mathrm{ball}}
 \begin{cases}
 N^{1-s/2},&0<s<1,\\
 N^{1/(1+s)},&s\ge1.
 \end{cases}
\]
It suffices to allow smooth coefficients in any fixed positive-radius bounded \(C^s(\mathbb R^d)\) ball centered at 1, even with \(3/4\le\sigma\le5/4\) and \(\sigma(0)=1\). Use bounded derivatives through integer orders and the usual Hölder seminorm between integers. The construction also works for \(C^{k-1,1}\) at integer \(s=k\). Nothing is conditioned on an independent covariate. The output contains only the diffusion itself.

## A sign experiment on separated observation blocks

Set
\[
 m=\begin{cases}1,&s<1,\\ \lfloor N^{s/(1+s)}\rfloor,&s\ge1,\end{cases}
 \quad h=m/N,\qquad r=A\sqrt h,\qquad K=\lfloor 1/r^2\rfloor,
\]
with a sufficiently large fixed integer \(A\). Use starts \(t_k=kr^2\), \(0\le k<K\), each followed by the first \(m\) grid increments, through \(t_k+h\). These are grid dates since \(Nr^2=A^2m\). We leave a gap between successive observation blocks.

Tile space by half-open cubes \(Q=q+[0,r)^d\). Let \(\psi\) be a smooth bump supported inside the unit cube, taking values in \([0,1]\) and equal to 1 on \([1/4,3/4]^d\). Give each cube an independent fair sign \(\theta_Q\) and write
\[
 \sigma(x)=1+\beta\theta_Q\psi((x-q)/r),\qquad
 \beta=a r^s,\qquad x\in Q .
\]
Choose \(a>0\) sufficiently small independently of \(A,N\), then take \(N\) large enough that \(r\le1\). Derivative bounds of order \(j\) for the perturbation are \(O(a r^{s-j})\), giving the claimed norm bound by scaling, also across boundaries since bumps vanish in a fixed relative collar. For each \(N\) all inputs are globally Lipschitz, so the SDE has a unique strong solution. The Lipschitz constants need not be uniform in \(N\).

Call \(q+r[3/8,5/8]^d\) the core of \(Q\). Retain a block if its start lies in a core that has not previously been used. This decision is measurable at the block start. For now fix all signs. All probability bounds below are uniform in them.

## Many different cores are retained

From any start \(x=X_t\), use the same Brownian motion for the actual path and a unit-diffusion increment. Conditional Itô isometry gives
\[
 E_t\big|X_{t+r^2}-x-(B_{t+r^2}-B_t)\big|^2\le d\beta^2r^2 .
\]
A normal step of scale \(r\) lands in \(q+r[7/16,9/16]^d\) of the starting cube with probability bounded below uniformly in the starting point, by the normal density on a bounded set in scaled coordinates. A discrepancy smaller than \(r/16\) keeps the endpoint in the core. Since \(\beta\to0\), the conditional probability of a core start at \(t_{k+1}\) given the history at \(t_k\) is at least a constant \(p>0\). Bounded martingale differences give at least \(pK/2\) core starts with probability \(1-o(1)\).

For a cube \(Q\) let \(n_Q\) count all block starts there, including those outside its core. We claim
\[
 E\sum_Q n_Q^2\le C K.
\]
Indeed, uniformly in the state at \(t_k\) and for any cube known then,
\[
 E_{t_k}\sum_{j=k}^{K-1}\mathbf1_{\{X_{t_j}\in Q\}}\le C .
\]
To see this, let \(Q^*\) enlarge \(Q\) by a fixed multiple of \(r\) on every side. On \(X_{t_j}\in Q\), for each \(0\le u\le r^2\) we have conditional probability at least \(1/2\) of \(X_{t_j+u}\in Q^*\), by the second moment bound \(d(5/4)^2u\) for the displacement. The disjoint intervals after these starts therefore charge at least \(r^2/2\) of expected occupation per visit. On the other hand the expected occupation after \(t_k\) is bounded by
\[
 (4/3)^2\int_0^\infty \min(1,C r^d v^{-d/2})\,dv\le C' r^2 .
\]
In fact, the scalar clock \(V(u)=\int_{t_k}^{t_k+u}\sigma^2(X_w)\,dw\) is strictly increasing. The time-changed displacement \(X_{t_k+V^{-1}(v)}-X_{t_k}\) is conditionally standard Brownian motion by the continuous martingale characterization, since its covariation matrix at \(v\) is \(vI_d\). Changing variables costs at most \((4/3)^2\), and the displayed integrand bounds the Gaussian mass of \(Q^*\). This is where \(d>2\) enters. Taking the cube of the start at \(t_k\) and summing over \(k\) proves the claim.

For any fixed \(\eta>0\), Markov's inequality gives \(\sum_Q n_Q^2\le CK/\eta\) outside probability \(\eta\). Cauchy–Schwarz applied to the core starts now yields at least \(c_\eta K\) retained blocks with probability \(1-\eta-o(1)\).

## A bounded score from the exact SDE

At a retained start \(t=t_k\) in \(Q\), put \(b=1+\beta\theta_Q\). Couple the block to \(X_t+b(B_{t+u}-B_t)\), \(0\le u\le h\). The paths coincide until leaving the plateau of \(Q\). The conditional probability of such exit by time \(h\) is at most \(C_d h/r^2=C_d/A^2\) by the martingale maximal inequality, since the start is at least \(r/8\) from the plateau boundary. Write \(\Delta_i X^1\) for the \(i\)-th first-coordinate grid increment in the block.

**Rough coefficients, \(0<s<1\).** Use the score
\[
 S_k=e^{-1/2}-\cos(\sqrt N\,\Delta_1 X^1).
\]
For the frozen path its conditional mean is \(e^{-1/2}-e^{-b^2/2}\), with sign \(\theta_Q\) and magnitude at least \(c\beta\) by the derivative bound on \([3/4,5/4]\). An exit bound alone would give an error of constant order. Instead use the fact that after exit the diffusion coefficient differs from \(b\) by at most \(2\beta\). Itô isometry gives
\[
 E_t\left|\sqrt N(\Delta_1 X^1-b\Delta_1 B^1)\right|^2
 \le 4\beta^2 P_t(\text{exit by }h)\le C_d\beta^2/A^2 ,
\]
since \(Nh=1\). The cosine is 1-Lipschitz, so the error in conditional mean is at most \(C'_d\beta/A\). Choosing \(A\) large yields \(E_t[\theta_Q S_k]\ge c'\beta\).

**Smooth coefficients, \(s\ge1\).** Use
\[
 S_k=\operatorname{sgn}\left(\frac{N}{m}\sum_{i=1}^m(\Delta_i X^1)^2-1\right).
\]
For the frozen path the quantity before subtracting 1 has mean \(b^2\) and variance \(2b^4/m\), and \(|b^2-1|\ge\beta\). The conditional probability of error, including ties, for the true path is at most
\[
 \frac{C}{m\beta^2}+\frac{C_d}{A^2},
 \qquad m\beta^2=a^2 A^{2s}m^{1+s}N^{-s}\ge 2^{-1-s}a^2 A^{2s}.
\]
Choose \(A\) large enough to make this at most \(1/4\), obtaining \(E_t[\theta_Q S_k]\ge 1/2\).

## Transfer to an adaptive sampler with fixed TV error

Set \(\gamma=\beta\) for \(s<1\) and \(\gamma=1\) otherwise. For a skeleton and sign field define
\[
 T=\sum_{k\ \mathrm{retained}}\theta_{Q(X_{t_k})} S_k .
\]
Each score is bounded by 2, and each label occurs at most once, even on an arbitrary sampler output. For a true path with fixed signs the sum minus its predictable conditional means has second moment at most \(4K\), because a block finishes before the next start. Since \(K\gamma^2\to\infty\) in both regimes, the retained-count and drift bounds imply
\[
 P_\theta(T\ge c'_\eta K\gamma)\ge 1-\eta-o(1).
\]
The test uses the signs only for analysis. TV transfers this event separately for each input. Average over the independent signs, and fix \(0<\eta<1-\varepsilon\). A sampler must have \(E|T|\gtrsim K\gamma\).

Disclose the full sign of each queried cube to the sampler, even for queries in a zero region. Conditional on its independent random tape and adaptive transcript, all unqueried signs remain independent fair signs, while the output, retained labels and scores are fixed. The queried labels contribute at most twice the number of calls in absolute value. The others have conditional second moment at most \(4K\). Hence
\[
 E|T|\le 2E[\#\mathrm{calls}]+2\sqrt K .
\]
This forces average cost \(\gtrsim K\gamma\), hence the same worst-case lower bound. Now \(K\asymp N/m\), giving the two asserted rates. The proof never approximates the joint skeleton by an Euler law.
