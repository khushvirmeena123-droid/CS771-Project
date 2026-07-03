import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

# You are allowed to import any submodules of numpy or sklearn e.g. np.random.randint for random initialization or sklearn.metrics.accuracy_score to calculate accuracy of a learnt model
# You are not allowed to use other libraries such as scipy, keras, tensorflow etc

# SUBMIT YOUR CODE AS A SINGLE PYTHON (.PY) FILE INSIDE A ZIP ARCHIVE
# THE NAME OF THE PYTHON FILE MUST BE submit.py

# DO NOT CHANGE THE NAME OF THE METHODS my_latent, my_latent_updated etc BELOW
# THESE WILL BE INVOKED BY THE EVALUATION SCRIPT. CHANGING THESE NAMES WILL CAUSE EVALUATION FAILURE

# You may define any new functions, variables, classes here

# ----------------------------------------------------------------------------------
# Helper: standard arbiter-PUF challenge -> feature encoding phi : {0,1}^k -> {-1,1}^k
# phi(c)_i = prod_{j=i}^{k-1} (1 - 2 c_j)   (cumulative product from the right)
# ----------------------------------------------------------------------------------
def _phi_encode( C ):
	D = 1 - 2 * C
	Phi = np.cumprod( D[:, ::-1], axis = 1 )[:, ::-1]
	return Phi

# Insert the (candidate) middle bit z at position 8 of a 16-bit challenge to get a 17-bit challenge
def _insert_mid( C, z ):
	z = np.asarray( z ).reshape( -1, 1 )
	return np.hstack( [ C[:, :8], z, C[:, 8:] ] )

def _logsig( t ):
	return -np.logaddexp( 0, -t )

# Fits w, b for the 17-bit model given a fixed assignment of the latent bits z
def _fit_response_model( C, y, z ):
	Phi = _phi_encode( _insert_mid( C, z ) )
	clf = LogisticRegression( C = 1.0, max_iter = 1000, tol = 1e-4 )
	clf.fit( Phi, y )
	return clf.coef_.ravel(), clf.intercept_[0]

################################
# Non Editable Region Starting #
################################
def my_latent( X, y ):
################################
#  Non Editable Region Ending  #
################################

	# Use this method to find optimal combination of 17-bit model and latent variables
	# You may perform repeated initialization internally yourself to avoid unluckiness
	# However, the evaluation code will itself run repetitions to take the best result

	X = np.asarray( X )
	y = np.asarray( y ).ravel()
	n = X.shape[0]
	rng = np.random.default_rng( 0 )

	Phi0 = _phi_encode( _insert_mid( X, np.zeros( n, dtype = int ) ) )
	Phi1 = _phi_encode( _insert_mid( X, np.ones( n, dtype = int ) ) )

	best_acc = -1
	best_w = best_b = best_z = None

	n_restarts = 5
	max_iter = 15

	for r in range( n_restarts ):
		z = rng.integers( 0, 2, size = n )
		w = b = None
		prev_z = None

		for it in range( max_iter ):
			w, b = _fit_response_model( X, y, z )

			# Hard (winner-take-all) E-step: since the latent prior is uniform (0.5, 0.5),
			# the posterior-maximizing z_i is simply the value that makes the response model
			# most confident about the observed response r_i.
			s0 = Phi0 @ w + b
			s1 = Phi1 @ w + b
			score0 = ( 2 * y - 1 ) * s0
			score1 = ( 2 * y - 1 ) * s1
			z_new = ( score1 > score0 ).astype( int )

			if prev_z is not None and np.array_equal( z_new, prev_z ):
				z = z_new
				break
			prev_z = z_new
			z = z_new

		pred = ( _phi_encode( _insert_mid( X, z ) ) @ w + b > 0 ).astype( int )
		acc = np.mean( pred == y )

		if acc > best_acc:
			best_acc, best_w, best_b, best_z = acc, w, b, z.copy()

		if best_acc >= 0.999:
			break

	w = best_w
	b = best_b
	z = best_z.astype( bool )

	return w, b, z

################################
# Non Editable Region Starting #
################################
def my_latent_updated( X, y ):
################################
#  Non Editable Region Ending  #
################################

	# Use this method to find the optimal 17-bit and 16-bit models
	# You may perform repeated initialization internally yourself to avoid unluckiness
	# However, the evaluation code will itself run repetitions to take the best result

	X = np.asarray( X )
	y = np.asarray( y ).ravel()
	n = X.shape[0]
	rng = np.random.default_rng( 1 )

	Phi16 = _phi_encode( X )
	Phi0 = _phi_encode( _insert_mid( X, np.zeros( n, dtype = int ) ) )
	Phi1 = _phi_encode( _insert_mid( X, np.ones( n, dtype = int ) ) )

	best_acc = -1
	best_w = best_b = best_u = best_a = None

	n_restarts = 5
	max_iter = 15

	for r in range( n_restarts ):
		z = rng.integers( 0, 2, size = n )
		w = b = u = a = None
		prev_z = None

		for it in range( max_iter ):
			# M-step for the 17-bit response model, given current z
			w, b = _fit_response_model( X, y, z )

			# M-step for the 16-bit latent/prior model, given current z (z now plays
			# the role of the "label" being predicted by the hidden 16-bit PUF)
			clf_lat = LogisticRegression( C = 1.0, max_iter = 1000, tol = 1e-4 )
			clf_lat.fit( Phi16, z )
			u = clf_lat.coef_.ravel()
			a = clf_lat.intercept_[0]

			# Hard (winner-take-all) E-step: pick z_i to maximize
			# log P(r_i | z_i, ...) + log P(z_i | c_i, u, a)
			resp0 = ( 2 * y - 1 ) * ( Phi0 @ w + b )
			resp1 = ( 2 * y - 1 ) * ( Phi1 @ w + b )
			prior_score = Phi16 @ u + a
			prior0 = -prior_score
			prior1 = prior_score

			total0 = _logsig( resp0 ) + _logsig( prior0 )
			total1 = _logsig( resp1 ) + _logsig( prior1 )
			z_new = ( total1 > total0 ).astype( int )

			if prev_z is not None and np.array_equal( z_new, prev_z ):
				z = z_new
				break
			prev_z = z_new
			z = z_new

		pred = ( _phi_encode( _insert_mid( X, z ) ) @ w + b > 0 ).astype( int )
		acc = np.mean( pred == y )

		if acc > best_acc:
			best_acc, best_w, best_b, best_u, best_a = acc, w, b, u, a

		if best_acc >= 0.999:
			break

	w = best_w
	b = best_b
	u = best_u
	a = best_a

	return w, b, u, a
