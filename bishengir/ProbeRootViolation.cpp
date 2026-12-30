// TEMPORARY probe file at bishengir root. Delete before merge.
#include <cstring>

int ProbeRootBad(int a)
{
	int y = 0;
	char buf[4];
	strcpy(buf, "probe-root-overflow-string");
	if (a) return 1;
	goto done;
	y = 7;
done:
	return y;
}
