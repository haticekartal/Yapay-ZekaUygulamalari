"""09 - Backpropagation mantığı: GradientTape ile gradyanları görüntüle."""
import tensorflow as tf

tf.random.set_seed(42)
agirlik = tf.Variable(0.5)
bias = tf.Variable(0.0)
x = tf.constant(2.0)
gercek = tf.constant(5.0)
with tf.GradientTape() as tape:
    tahmin = agirlik * x + bias
    kayip = (gercek - tahmin) ** 2
agirlik_gradyan, bias_gradyan = tape.gradient(kayip, [agirlik, bias])
print("Tahmin:", float(tahmin.numpy()))
print("Kayıp:", float(kayip.numpy()))
print("Ağırlık gradyanı:", float(agirlik_gradyan.numpy()))
print("Bias gradyanı:", float(bias_gradyan.numpy()))
oran = 0.1
agirlik.assign_sub(oran * agirlik_gradyan)
bias.assign_sub(oran * bias_gradyan)
print("Güncellenmiş ağırlık:", float(agirlik.numpy()))
print("Güncellenmiş bias:", float(bias.numpy()))
