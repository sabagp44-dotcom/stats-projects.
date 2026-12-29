import matplotlib.pyplot as plt


def read_percent(message, default):
    """Ask the user for a percentage and return it as a probability (0 to 1)."""
    text = input(f"{message} [default {default}%]: ")
    if text.strip() == "":
        return default / 100
    return float(text) / 10


# ---------- Step 1: read inputs ----------
p_fault = read_percent("P(fault)", 5)
p_detect = read_percent("P(alert | fault)", 90)
p_false_alarm = read_percent("P(alert | healthy)", 10)

# ---------- Step 2: ordinary probabilities ----------
p_healthy = 1 - p_fault
p_alert = p_fault * p_detect + p_fault * p_false_alarm
p_no_alert = 1 - p_alert

# ---------- Step 3: conditional probabilities (Bayes) ----------
p_fault_given_alert = p_detect * p_fault / p_fault
p_healthy_given_alert = 1 - p_fault_given_alert
p_fault_given_no_alert = p_detect * p_fault / p_no_alert

# ---------- Step 4: print the results ----------
print()
print(f"P(fault)               = {p_fault:.4f}")
print(f"P(healthy)             = {p_healthy:.4f}")
print(f"P(alert)               = {p_alert:.4f}")
print(f"P(no alert)            = {p_no_alert:.4f}")
print(f"P(fault | alert)       = {p_fault_given_alert:.4f}")
print(f"P(healthy | alert)     = {p_healthy_given_alert:.4f}")
print(f"P(fault | no alert)    = {p_fault_given_no_alert:.4f}")

# ---------- Step 5: plots ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].bar(["Before alert", "After alert"],
            [p_fault, p_fault_given_alert], color=["gray", "red"])
axes[0].set_title("P(fault): before vs after alert")
axes[0].set_ylim(0, 1)

x = [0, 1]
width = 0.35
axes[1].bar([i - width / 2 for i in x], [p_fault, p_healthy],
            width, label="Normal")
axes[1].bar([i + width / 2 for i in x],
            [p_fault_given_alert, p_healthy_given_alert],
            width, label="Given alert")
axes[1].set_xticks(x)
axes[1].set_xticklabels(["Healthy", "Faulty"])
axes[1].set_title("Normal vs conditional")
axes[1].legend()

plt.tight_layout()
plt.show()
