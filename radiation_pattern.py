import numpy as np
import matplotlib.pyplot as plt

# 1. Configurações de estilo profissional
plt.rcParams.update({
    "text.usetex": True,              # Uso de LaTeX para a tipografia
    "font.family": "serif",           # Fonte serifada
    "font.size": 16,
    "grid.linestyle": ":",            # Grid pontilhado suave
    "grid.alpha": 0.6,
    "grid.color": "gray"
})

# 2. Definição do domínio, função e normalização
theta = np.linspace(0, 2 * np.pi, 500)
f_theta = 3 + np.cos(2 * theta)
r_norm = f_theta / np.max(f_theta)

# 3. Configuração da figura com projeção polar
fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={'projection': 'polar'})

# ==========================================================
# MUDANÇAS PARA COLOCAR O ZERO NA VERTICAL
# ==========================================================
# Coloca o ângulo 0 no topo (Norte)
ax.set_theta_zero_location("N")

# (Opcional) Faz os ângulos crescerem no sentido horário
ax.set_theta_direction(-1) 
# ==========================================================

# 4. Plotagem da curva
cor_linha = plt.cm.viridis(0.6) 
ax.plot(theta, r_norm, color=cor_linha, linewidth=2, 
        label=r"$\frac{3 + \cos(2\theta)}{4}$")
# 5. Formatação e limpeza dos eixos
# Define onde ficam as linhas de grade, mas esconde os números
ax.set_rticks([0.25, 0.50, 0.75, 1.0]) 
ax.set_yticklabels([])
# Aumente para 15, 20 ou o valor que achar melhor visualmente.
ax.tick_params(axis='x', pad=12)


# Ajusta as marcações dos ângulos (theta) para radianos
angles_pi = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, 5*np.pi/4, 3*np.pi/2, 7*np.pi/4]
labels_pi = [r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", 
             r"$\pi$", r"$5\pi/4$", r"$3\pi/2$", r"$7\pi/4$"]
ax.set_xticks(angles_pi)
ax.set_xticklabels(labels_pi)

# Configuração da legenda sem borda
#ax.legend(loc="upper right", bbox_to_anchor=(1.15, 1.15), frameon=False)
plt.savefig('radiation_pattern.pdf', bbox_inches='tight')
plt.tight_layout()
plt.show()