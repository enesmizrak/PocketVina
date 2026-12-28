/*

   Copyright (c) 2006-2010, The Scripps Research Institute

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

   Author: Dr. Oleg Trott <ot14@columbia.edu>, 
           The Olson Lab, 
           The Scripps Research Institute

*/

#ifndef VINA_MONTE_CARLO_H
#define VINA_MONTE_CARLO_H

#include "ssd.h"

// Parameters shared by the OpenCL host and the result refinement step.
struct monte_carlo {
	vec hunt_cap{10, 1.5, 10};
	fl min_rmsd = 0.5;
	sz num_saved_mins = 50;
	fl mutation_amplitude = 2;
	ssd ssd_par;
	int thread = 0;
	std::vector<int> search_depth;
};

#endif
