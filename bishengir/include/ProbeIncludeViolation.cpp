// TEMPORARY probe file under bishengir/include. Delete before merge.
#include <cstring>

int ProbeIncludeBad(int a)
{
	int y = 0;
	char buf[4];
	strcpy(buf, "probe-include-overflow-string");
	if (a) return 1;
	goto done;
	y = 7;
done:
	return y;
}
