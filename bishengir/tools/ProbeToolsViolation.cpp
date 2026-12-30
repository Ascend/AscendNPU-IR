// TEMPORARY probe file under bishengir/tools. Delete before merge.
#include <cstring>

int ProbeToolsBad(int a)
{
	int y = 0;
	char buf[4];
	strcpy(buf, "probe-tools-overflow-string");
	if (a) return 1;
	goto done;
	y = 7;
done:
	return y;
}
