from scipy.special import expit

def gradient_descent(data, grad, w, eta, b=None, T=1):
	new_w = np.copy(w)
	for _ in range(T):
		dLs = grad(data, w)
		for i, dLdw0_i in np.ndenumerate(dLs):
			new_w[i] += -eta*dLdw0_i

	return new_w

def stochastic_gradient_descent(data, grad, w, eta, b, T=1):
	n = len(data[0])
	m = n//b

	new_w = np.copy(w)
	for _ in range(T):
		shuffle = np.random.permutation(np.arange(n))
		x, y = data[:,shuffle].reshape((2,m,b))
		for j in range(m):
			new_w = gradient_descent([x[j],y[j]], grad, new_w, eta)

	return new_w

def run_algorithm(gradient_descent_f, data, f, loss_f, grad_loss_f, T, eta, w_init, b=None):
	dimension = len(w_init)

	w_all = np.zeros((T+1, dimension))
	w_all[0] = w_init

	loss_all = np.zeros(T+1)
	loss_all[0] = loss_f(f, data, w_all[0])

	for t in range(T):
		w_all[t+1] = gradient_descent_f(data, grad_loss_f, w_all[t], eta, b)
		loss_all[t+1] = loss_f(f, data, w_all[t+1])

	return w_all, loss_all

def print_results(data, f, loss_f, w_all, loss_all, landscape=False):
	T = len(w_all)
	dimension = len(w_all[0])

	m = [i for i in range(10)] + [10+15*i for i in range((T-9)//15)]

	print('init:\n')
	for i in range(dimension):
		print('\tw_%d=%f,' %(i, w_all[0, i]), end="")
	print('\tLoss = {}'.format(loss_f(f, data, w_all[0])))

	print('final:\n')
	for i in range(dimension):
		print('\tw_%d=%f,' %(i, w_all[-1, i]), end="")
	print('\tLoss = {}'.format(loss_f(f, data, w_all[-1])))

	plot_losses(T, loss_all, title='Loss over iterations')
	
	if landscape:
		L_loss_landscape(f, data, loss_f, -10, 3, 0.999, 1.003, gd_iters=[w_all[m,0],w_all[m,1]], step_x=0.1, step_y=0.0001)

def f1(x, w):
	return expit(linear(x, w))

def L1(model, data, w):
	e_i = data[1]*np.log2(model(data[0], w)) + (1 - data[1])*np.log2(1 - model(data[0], w))
	loss = -np.average(e_i)
	return loss

def grad_L1(data, w):

	ew0_i = data[1] - f1(data[0], w)
	ew1_i = ew0_i*data[0]

	dLdw0 = -np.average(ew0_i)
	dLdw1 = -np.average(ew1_i)

	return dLdw0, dLdw1

data1 = np.array([[ 10.63415642, -10.31804897,  -3.91323692,  13.47455445,
				 12.00245098,   7.01459213, -11.5083141 ,   7.83875   ,
				-11.21021617,   6.95282804,   7.79101979,  13.94835343,
					3.01243432,  11.67679791,  13.41197807,  14.61995534,
				 -8.70743264, -14.10312612, -11.68244994,  14.75202699,
					9.25316629,  -4.82661632,  -6.99915042,   6.49562369,
				-11.46126563,  -9.38897405,  -3.68953244,  -5.95603391,
				-10.80285714, -11.78004227],
			 [  1.        ,   0.        ,   0.        ,   1.        ,
					1.        ,   1.        ,   0.        ,   1.        ,
					0.        ,   1.        ,   1.        ,   1.        ,
					1.        ,   1.        ,   1.        ,   1.        ,
					0.        ,   0.        ,   0.        ,   1.        ,
					1.        ,   0.        ,   0.        ,   1.        ,
					0.        ,   0.        ,   0.        ,   0.        ,
					0.        ,   0.        ]])

w = 2*np.round(np.random.rand(2),2)
loss = L1(f1, data1,  w)
plot_model(f1, data1,  w, title=r'$f_1 = (1 + e^{-(%.2f + %.2fx)})^{-1} $' % (w[0], w[1]) + ' -> $L_1=$ ' + '%f'%loss)


w_all, loss_all = run_algorithm(gradient_descent, data1, f1, L1, grad_L1, 150, 1e-3, [0.0, 1.0])
print_results(data1, f1, L1, w_all, loss_all, True)