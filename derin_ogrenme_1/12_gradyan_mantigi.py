"""12 - Gradient descent mantığı: bir ağırlığı hatayı azaltacak biçimde güncelleme."""
# Basit y = w*x örneği: hedef 6, girdi 2. İdeal w=3
x, target, weight, learning_rate = 2.0, 6.0, 0.0, 0.1
for step in range(1, 16):
    predicted = weight * x
    error = predicted - target
    loss = error ** 2
    gradient = 2 * error * x  # (wx-target)^2 türevi
    weight -= learning_rate * gradient
    print(f"Adım {step:02d}: ağırlık={weight:.4f}, hata={loss:.4f}")
# Tam bir derin ağın geri yayılımı daha karmaşıktır.
