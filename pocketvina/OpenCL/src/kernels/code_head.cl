#include "kernel2.h"

#ifdef PV_AMD
#define PV_PRINTF(...) ((void)0)
#else
#define PV_PRINTF printf
#endif
