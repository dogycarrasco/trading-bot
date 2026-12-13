"""Orden de entradas: votos primero, fuerza de senal como desempate.

Antes `opportunities.sort(key=lambda x: -x["total"])` era estable, asi que
entre oportunidades con los mismos votos decidian el orden del universe.yaml
(los core siempre antes que los tematicos). Este modulo fija la regla y la
hace testeable.
"""


def rank_opportunities(opps):
    """Devuelve las oportunidades ordenadas de mejor a peor.

    Criterio: mas votos, luego mas fuerza (tendencia / ATR) y por ultimo
    simbolo, para que dos corridas con los mismos datos den el mismo orden.
    """
    return sorted(
        opps,
        key=lambda o: (-int(o.get("total") or 0), -float(o.get("strength") or 0.0), o.get("symbol") or ""),
    )


def rank_by_momentum(opps):
    """Ordena por momentum combinado 3/6/12m (mayor primero), desempate por
    votos y simbolo. Las oportunidades sin momentum van al final.

    Paso 2 (rotacion mensual por momentum): reemplaza el criterio de votos
    como llave primaria de orden, sin tocar el filtro BUY de las 4 capas.
    """
    def _mom(o):
        m = o.get("momentum")
        return m if m is not None else -1e9
    return sorted(
        opps,
        key=lambda o: (-_mom(o), -int(o.get("total") or 0), o.get("symbol") or ""),
    )
