#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

void testCUDA(cudaError_t error, const char *file, int line)  {
	if (error != cudaSuccess) {
	   printf("There is an error in file %s at line %d\n", file, line);
       exit(EXIT_FAILURE);
	}
}

#define testCUDA(error) (testCUDA(error, __FILE__ , __LINE__))

void print_array(int *tab, int len) {
	printf("\n[");
	for(int i = 0; i < len - 1; i++) {
		printf("%d, ", tab[i]);
	}
	printf("%d]\n", tab[len - 1]);
}

//================================================================//
__global__ void mergeSmall_k(int *A, int lenA, int *B, int lenB, int *M) {
	if((lenA + lenB) > 1024) return;
	int i, K[2], P[2], offset, Q[2], boo;

	i = threadIdx.x;
  extern __shared__ int Array[];
  int *aShared = Array;
  int *bShared = Array + lenA;

  if(i < lenA)
      aShared[i] = A[i];
  if(i < lenB)
      bShared[i] = B[i];
  __syncthreads();

  if(i < (lenA+lenB)){
    if(i > lenA) {
      K[0] = i - lenA;
      K[1] = lenA;
      P[0] = lenA;
      P[1] = i - lenA;
    } else {
      K[0] = 0;
      K[1] = i;
      P[0] = i;
      P[1] = 0;
    }

    boo = 0;
    while(boo == 0 && (i < lenA + lenB)) {
      offset = abs(K[1] - P[1]) / 2;
      Q[0] = K[0] + offset;
      Q[1] = K[1] - offset;

      if((Q[1] >= 0) && (Q[0] <= lenB) && ((Q[1] == lenA) || (Q[0] == 0) || (aShared[Q[1]] > bShared[Q[0] - 1]))) {
        if((Q[0] == lenB) || (Q[1] == 0) || (aShared[Q[1] - 1] <= bShared[Q[0]])) {
          if((Q[1] < lenA) && ((Q[0] == lenB) || (aShared[Q[1]] <= bShared[Q[0]]))) {
            M[i] = aShared[Q[1]];
          } else {
            M[i] = bShared[Q[0]];
          }
          boo = 1;
          break;
        } else {
            K[0] = Q[0] + 1;
            K[1] = Q[1] - 1;
        }
      } else {
        P[0] = Q[0] - 1;
        P[1] = Q[1] + 1;
      }
    }
  }
}

//================================================================//

__global__ void mergeSmallBatch_k(int nb, int *tab_A, int *tab_B, int *tab_M, int dA, int dB) {
	int d = dA + dB;
	if(d > 1024) return;

	// Indice de l'élément de tab_m[i] géré par la thread
	int tidx = threadIdx.x % d;

	// Numéro du groupe de threads dans le bloc qui s'occupe des mêmes tab_m[i]
	int Qt = (threadIdx.x - tidx) / d;

	// Indice du premier tableau à calculer dans tab_m pour ce groupe de threads
	int gbx = Qt + blockIdx.x * (blockDim.x / d);

	int K[2], P[2], offset, Q[2], boo, boo2 = 0;

	// Gestion de la mémoire partagée
  extern __shared__ int Array[];

	// Tableau A et B en partagé
  int *aShared = Array;
  int *bShared = Array + dA * (blockDim.x / d);

	// Condition de terminaison du programme
	int *boo3 = Array + blockDim.x;
	__syncthreads();
	if(threadIdx.x == 0)
		*boo3 = 0;
	__syncthreads();

	while((*boo3) == 0) {
		// Assignation des éléments à traiter pour chaque thread
		__syncthreads();
		if(gbx >= nb) {
			if(threadIdx.x == 0)
				// Arrêt du programme
				*boo3 = 1;
			else
				// Arrêt du thread
				boo2 = 1;
		} else {
		  if(tidx < dA) {
		    aShared[Qt * dA + tidx] = tab_A[gbx * dA + tidx];
		  } else {
	    	bShared[Qt * dB + tidx - dA] = tab_B[gbx * dB + tidx - dA];
			}
		}
	  __syncthreads();

		// Cas d'arrêt du thread
		if(((*boo3) != 0) || (boo2 != 0)) continue;

		if(tidx > dA) {
			K[0] = tidx - dA;
			K[1] = dA;
			P[0] = dA;
			P[1] = tidx - dA;
		} else {
			K[0] = 0;
			K[1] = tidx;
			P[0] = tidx;
			P[1] = 0;
		}

		boo = 0;
		while(boo == 0 && (tidx < d)) {
			offset = abs(K[1] - P[1]) / 2;
			Q[0] = K[0] + offset;
			Q[1] = K[1] - offset;

			if((Q[1] >= 0) && (Q[0] <= dB) && ((Q[1] == dA) || (Q[0] == 0) || (aShared[Qt * dA + Q[1]] > bShared[Qt * dB + Q[0] - 1]))) {
				if((Q[0] == dB) || (Q[1] == 0) || (aShared[Qt * dA + Q[1] - 1] <= bShared[Qt * dB + Q[0]])) {
					if((Q[1] < dA) && ((Q[0] == dB) || (aShared[Qt * dA + Q[1]] <= bShared[Qt * dB + Q[0]]))) {
						//atomicAdd(&(tab_M[gbx * d + tidx]), aShared[Qt * dA + Q[1]]);
						tab_M[gbx * d + tidx] = aShared[Qt * dA + Q[1]];
					} else {
						//atomicAdd(&(tab_M[gbx * d + tidx]), bShared[Qt * dB + Q[0]]);
						tab_M[gbx * d + tidx] = bShared[Qt * dB + Q[0]];
					}
					boo = 1;
					break;
				} else {
					K[0] = Q[0] + 1;
					K[1] = Q[1] - 1;
				}
			} else {
				P[0] = Q[0] - 1;
				P[1] = Q[1] + 1;
			}
		}
		gbx += gridDim.x * (blockDim.x / d);
	}
}

//================================================================//

__global__ void sortSmallBatch_k(int nb, int *tab_A, int *tab_M, int d) {
	// Gestion des cas spécials
	if(d <= 0 || d > 1024) return;

	// Indice de l'élément de tab_m[i] géré par la thread
	int tidx = threadIdx.x % d;

	// Numéro du groupe de threads dans le bloc qui s'occupe des mêmes tab_m[i]
	int Qt = (threadIdx.x - tidx) / d;

	// Indice du premier tableau à calculer dans tab_m pour ce groupe de threads
	int gbx = Qt + blockIdx.x * (blockDim.x / d);

	int K[2], P[2], offset, Q[2], boo, boo2 = 0, tab_len, sQt, stidx, dA, dB;

	// Element trié avec sa position
  int mShared[2];

	// Gestion de la mémoire partagée
  extern __shared__ int Array[];

	// Tableau des éléments non triés
  int *aShared = Array;

	// Condition de terminaison du programme
	int *boo3 = Array + blockDim.x;
	__syncthreads();
	if(threadIdx.x == 0)
		*boo3 = 0;
	__syncthreads();

	while(*boo3 == 0) {
		// Assignation des éléments à traiter pour chaque thread
		__syncthreads();
		if(gbx >= nb) {
			if(threadIdx.x == 0)
				// Arrêt du programme
				*boo3 = 1;
			else
				// Arrêt du thread
				boo2 = 1;
		} else {
		  aShared[Qt * d + tidx] = tab_A[gbx * d + tidx];
		}
	  __syncthreads();

		// Cas d'arrêt du thread
		if((*boo3) != 0) continue;

		// Cas 1 élément
		if(d == 1) {
			if(boo2 == 0) tab_M[gbx + tidx] = aShared[Qt + tidx];
			gbx += gridDim.x * (blockDim.x / d);
			continue;
		}

		// Comparaison des éléments 2 à 2 (premier tour)
		if(boo2 == 0) {
			if(tidx % 2 == 0) {
				if(tidx + 1 < d) {
					if(aShared[Qt * d + tidx] <= aShared[Qt * d + tidx + 1]) {
						mShared[0] = Qt * d + tidx;
						mShared[1] = aShared[Qt * d + tidx];
					} else {
						mShared[0] = Qt * d + tidx;
						mShared[1] = aShared[Qt * d + tidx + 1];
					}
				} else {
					mShared[0] = Qt * d + tidx;
					mShared[1] = aShared[Qt * d + tidx];
				}
			} else {
				if(aShared[Qt * d + tidx] >= aShared[Qt * d + tidx - 1]) {
					mShared[0] = Qt * d + tidx;
					mShared[1] = aShared[Qt * d + tidx];
				} else {
					mShared[0] = Qt * d + tidx;
					mShared[1] = aShared[Qt * d + tidx - 1];
				}
			}
		}

		// Taille initiale de tableau
		tab_len = 2;

		while(tab_len <= (d / 2) * (1 + (d % 2))) {
			// Initialisation du tableau de données
			__syncthreads();
			if(boo2 == 0) aShared[mShared[0]] = mShared[1];
			__syncthreads();
			if(boo2 == 1) {
				tab_len = tab_len * 2;
				continue;
			}

			// Indices du sous-groupe de threads
			stidx = tidx % (2 * tab_len);
			sQt = tidx / (2 * tab_len);

			// Calcul de la longeur des tableaux
			if((sQt + 1) * 2 * tab_len <= d) {
				dA = tab_len;
				dB = tab_len;
			} else {
				if(sQt * 2 * tab_len + tab_len + 1 <= d) {
					dA = tab_len;
					dB = d - sQt * 2 * tab_len - tab_len;
				} else {
					mShared[0] = Qt * d + sQt * 2 * tab_len + stidx;
					mShared[1] = aShared[Qt * d + sQt * 2 * tab_len + stidx];
					tab_len = 2 * tab_len;
					continue;
				}
			}

			if(stidx > dA) {
				K[0] = stidx - dA;
				K[1] = dA;
				P[0] = dA;
				P[1] = stidx - dA;
			} else {
				K[0] = 0;
				K[1] = stidx;
				P[0] = stidx;
				P[1] = 0;
			}

			boo = 0;
			while(boo == 0) {
				offset = abs(K[1] - P[1]) / 2;
				Q[0] = K[0] + offset;
				Q[1] = K[1] - offset;

				if((Q[1] >= 0) && (Q[0] <= dB) && ((Q[1] == dA) || (Q[0] == 0) || (aShared[Qt * d + sQt * 2 * tab_len + Q[1]] > aShared[Qt * d + sQt * 2 * tab_len + dA + Q[0] - 1]))) {
					if((Q[0] == dB) || (Q[1] == 0) || (aShared[Qt * d + sQt * 2 * tab_len + Q[1] - 1] <= aShared[Qt * d + sQt * 2 * tab_len + dA + Q[0]])) {
						if((Q[1] < dA) && ((Q[0] == dB) || (aShared[Qt * d + sQt * 2 * tab_len + Q[1]] <= aShared[Qt * d + sQt * 2 * tab_len + dA + Q[0]]))) {
							mShared[0] = Qt * d + sQt * 2 * tab_len + stidx;
							mShared[1] = aShared[Qt * d + sQt * 2 * tab_len + Q[1]];
						} else {
							mShared[0] = Qt * d + sQt * 2 * tab_len + stidx;
							mShared[1] = aShared[Qt * d + sQt * 2 * tab_len + dA + Q[0]];
						}
						boo = 1;
						break;
					} else {
						K[0] = Q[0] + 1;
						K[1] = Q[1] - 1;
					}
				} else {
					P[0] = Q[0] - 1;
					P[1] = Q[1] + 1;
				}
			}
			tab_len = 2 * tab_len;
		}
		tab_M[gbx * d + tidx] = mShared[1];
		gbx += gridDim.x * (blockDim.x / d);
	}
}

//================================================================//

void question1(int na, int nb) {
	int *A, *B, *M, a[na], b[nb], *m;

	printf("Question 1\n");

	printf("Length of A = %d, Length of B = %d\n", na, nb);

	// Outils de mesure de performance
	cudaEvent_t start, stop;
	float milliseconds = 0;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	// Allocation mémoire
	m = (int*) malloc((na + nb) * sizeof(int));
	testCUDA(cudaMalloc((void**) &A, na * sizeof(int)));
	testCUDA(cudaMalloc((void**) &B, nb * sizeof(int)));
	testCUDA(cudaMalloc((void**) &M, (na + nb) * sizeof(int)));

	//> init A
	for(int i = 0; i < na; i++) {
		a[i] = 2 * i;
	}
	testCUDA(cudaMemcpy(A, a, na * sizeof(int),	cudaMemcpyHostToDevice));
	print_array(a, na);

	//> init B
	b[0] = 0;
	for(int i = 1; i < nb; i++) {
		b[i] = b[i - 1];
		if((i % 3 == 0) && (b[i] < 2 * i)) {
			b[i] = b[i] + 7;
		}
	}
	testCUDA(cudaMemcpy(B, b, nb*sizeof(int),	cudaMemcpyHostToDevice));
	print_array(b, nb);

	// Lancement du kernel
	cudaEventRecord(start);
	mergeSmall_k<<<1, 1024, (na + nb) * sizeof(int)>>>(A, na, B, nb, M);
	cudaEventRecord(stop);

	// Copie du résultat dans le CPU
	testCUDA(cudaMemcpy(m, M, (na + nb) * sizeof(int),	cudaMemcpyDeviceToHost));

	// Affichage du résultat
	print_array(m, na + nb);

	// Affichage de la durée
	cudaEventSynchronize(stop);
	cudaEventElapsedTime(&milliseconds, start, stop);
	printf("Temps mesuré = %9.3f millisecondes\n", milliseconds);

	// Libération mémoire
	testCUDA(cudaFree(A));
	testCUDA(cudaFree(B));
	testCUDA(cudaFree(M));
	free(m);
	printf("Fini !\n\n");
}

//================================================================//

void question5(int numblock, int dA, int dB, int n, float* measure) {
	if(dA <= 0 || dB <= 0 || dA + dB > 1024) {
		*measure = 0.;
		return;
	}
	int numthread, d, *tab_a, *tab_b, *tab_m, **cpu_m;

	/*printf("Question 5\n");

	printf("Length of Ai = %d, Length of Bi = %d\n", dA, dB);
	printf("Number of Ai/Bi = %d, Number of blocks = %d\n", n, numblock);*/

	// Outils de mesure de performance
	cudaEvent_t start, stop;
	float milliseconds = 0;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	// Paramètres
	d = dA + dB;
	numthread = d * (1024 / d);
	//printf("Number of threads : %d\n", numthread);

	// Tableau temporaire
	int t[d];

	// Allocation mémoire
	testCUDA(cudaMalloc(&tab_a, n * dA * sizeof(int)));
	testCUDA(cudaMalloc(&tab_b, n * dB * sizeof(int)));
	testCUDA(cudaMalloc(&tab_m, n * d * sizeof(int)));
	cpu_m = (int**) malloc(n * d * sizeof(int));

	for(int j = 0; j < n; j++) {
		cpu_m[j] = (int*) malloc(d * sizeof(int));
	}

	//> init tab_a
	for(int j = 0; j < n; j++) {
		for(int i = 0; i < dA; i++) {
			t[i] = 2 * i;
		}
		testCUDA(cudaMemcpy(&(tab_a[j * dA]), t, dA * sizeof(int), cudaMemcpyHostToDevice));
	}
	//print_array(t, dA);

	//> init tab_b
	for(int j = 0; j < n; j++) {
		t[0] = 0;
		for(int i = 1; i < dB; i++) {
			t[i] = t[i - 1];
			if((i % 3 == 0) && (t[i] < 2 * i)) {
				t[i] = t[i] + 7;
			}
		}
		testCUDA(cudaMemcpy(&(tab_b[j * dB]), t, dB * sizeof(int), cudaMemcpyHostToDevice));
	}
	//print_array(t, dB);

	//> init tab_m
	for(int j = 0; j < n; j++) {
		for(int i = 0; i < d; i++) {
			t[i] = 0;
		}
		testCUDA(cudaMemcpy(&(tab_m[j * d]), t, d * sizeof(int), cudaMemcpyHostToDevice));
	}

	// Lancement du kernel
	cudaEventRecord(start);
	mergeSmallBatch_k<<<numblock, numthread, (1 + numthread) * sizeof(int)>>>(n, tab_a, tab_b, tab_m, dA, dB);
	testCUDA(cudaDeviceSynchronize());
	cudaEventRecord(stop);

	/*// Copie du résultat dans le CPU
	for(int j = 0; j < n; j++) {
		testCUDA(cudaMemcpy(cpu_m[j], &(tab_m[j * d]), d * sizeof(int), cudaMemcpyDeviceToHost));
	}*/

	/*// Affichage du résultat
	for(int j = 0; j < n; j++) {
		printf("\ntab_m[%d]", j);
		print_array(cpu_m[j], d);
	}*/

	// Affichage de la durée
	cudaEventSynchronize(stop);
	cudaEventElapsedTime(&milliseconds, start, stop);
	*measure = milliseconds;
	//printf("Temps mesuré = %9.3f millisecondes\n", milliseconds);

	// Libération mémoire
	for(int j = 0; j < n; j++) {
		free(cpu_m[j]);
	}

	testCUDA(cudaFree(tab_a));
	testCUDA(cudaFree(tab_b));
	testCUDA(cudaFree(tab_m));
	free(cpu_m);
	//printf("Fini !\n\n");
}

//================================================================//

void question6(int numblock, int d, int n, float *measure) {
	if(d <= 0 || d > 1024) {
		*measure = 0.;
		return;
	}
	int numthread, *tab_a, *tab_m, **cpu_m;

	//printf("Question 6\n");

	//printf("Length of Mi = %d\n", d);
	//printf("Number of Mi = %d, Number of blocks = %d\n", n, numblock);

	// Outils de mesure de performance
	cudaEvent_t start, stop;
	float milliseconds = 0;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	// Paramètres
	numthread = d * (1024 / d);
	//printf("Number of threads : %d\n", numthread);

	// Tableau temporaire
	int t[d];

	// Allocation mémoire
	testCUDA(cudaMalloc(&tab_a, n * d * sizeof(int)));
	testCUDA(cudaMalloc(&tab_m, n * d * sizeof(int)));
	cpu_m = (int**) malloc(n * d * sizeof(int));

	for(int j = 0; j < n; j++) {
		cpu_m[j] = (int*) malloc(d * sizeof(int));
	}

	//> init tab_a
	for(int j = 0; j < n; j++) {
		for(int i = 0; i < d; i++) {
			t[i] = rand() % 1001;
		}
		testCUDA(cudaMemcpy(&(tab_a[j * d]), t, d * sizeof(int), cudaMemcpyHostToDevice));
	}
	//print_array(t, d);

	//> init tab_m
	for(int j = 0; j < n; j++) {
		for(int i = 0; i < d; i++) {
			t[i] = 0;
		}
		testCUDA(cudaMemcpy(&(tab_m[j * d]), t, d * sizeof(int), cudaMemcpyHostToDevice));
	}

	// Lancement du kernel
	cudaEventRecord(start);
	sortSmallBatch_k<<<numblock, numthread, (int) ((numthread + 1) * sizeof(int))>>>(n, tab_a, tab_m, d);
	testCUDA(cudaDeviceSynchronize());
	cudaEventRecord(stop);

	/*// Copie du résultat dans le CPU
	for(int j = 0; j < n; j++) {
		testCUDA(cudaMemcpy(cpu_m[j], &(tab_m[j * d]), d * sizeof(int), cudaMemcpyDeviceToHost));
	}*/

	/*// Affichage du résultat
	for(int j = 0; j < n; j++) {
		printf("\ntab_m[%d]", j);
		print_array(cpu_m[j], d);
	}*/

	// Affichage de la durée
	cudaEventSynchronize(stop);
	cudaEventElapsedTime(&milliseconds, start, stop);
	//printf("Temps mesuré = %9.3f millisecondes\n", milliseconds);
	*measure = milliseconds;

	// Libération mémoire
	for(int j = 0; j < n; j++) {
		free(cpu_m[j]);
	}

	testCUDA(cudaFree(tab_a));
	testCUDA(cudaFree(tab_m));
	free(cpu_m);
	//printf("Fini !\n\n");
}

//================================================================//

int main(void) {
	float measure[1024];

	srand(time(NULL));

	//question1(lenA, lenB)
	//question1(100, 200);

	//question5(numblock, lenA, lenB, N, time)
	question5(100, 0, 0, 1000, &(measure[0]));
	printf("\n%9.3f", measure[0]);
	for(int i = 1; i <= 1024; i++) {
		question5(100, (i / 2) + (i % 2), i / 2, 1000, &(measure[i]));
		printf(",%9.3f", measure[i]);
	}
	printf("\nk");

	question5(100, 0, 0, 1000, &(measure[0]));
	printf("\n%9.3f", measure[0]);
	for(int i = 0; i <= 1023; i++) {
		question5(100, i, 1, 1000, &(measure[i]));
		printf(",%9.3f", measure[i]);
	}
	printf("\nk");

	//question6(numblock, len, N, time)
	question6(100, 0, 1000, &(measure[0]));
	printf("\n%9.3f", measure[0]);
	for(int i = 1; i <= 1024; i++) {
		question6(100, i, 1000, &(measure[i]));
		printf(",%9.3f", measure[i]);
	}
	printf("\nk");
	return 0;
}
